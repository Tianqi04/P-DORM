"""
RDumb_OURS: RDumb (Press et al., NeurIPS 2023) + P-DORM optimizer

RDumb: periodic full model reset + ETA-style weighted entropy (see methods/rdumb.py
for the vanilla version and its design notes).

Integration (same pattern as methods/tent_ours.py):
  - Replaces standard Adam/SGD with AdaTTAOptimizer / AdaTTASGDOptimizer
    (k/W/W_min/c_low/tau_v parameter interface).
  - Between RDumb's periodic full resets, P-DORM's per-layer reset protects
    against gradient anomalies (drifting/collapse) — i.e. the coarse periodic
    full reset (RDumb) + fine per-layer anomaly reset (P-DORM) operate on top
    of each other.

Reset semantics:
  - base.reset() restores model weights AND optimizer state (torch default
    state_dict: exp_avg / exp_avg_sq) to the source snapshot, then clears the
    prediction EMA. The update counter is monotonic (never reset) so the RDumb
    schedule stays global — same semantics as the reference implementation.
  - The periodic reset happens AFTER the T-th update step; the outputs returned
    for that batch are the pre-reset (adapted) predictions.
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.Optimizer_AdaTTA.adat_sgd import AdaTTASGDOptimizer
from methods.Optimizer_AdaTTA.adat_adam import AdaTTAOptimizer
from methods.Optimizer_AdaTTA.adat_rmsprop import AdaTTARMSpropOptimizer
from methods.Optimizer_AdaTTA.adat_adabelief import AdaTTAAdaBeliefOptimizer
from methods.Optimizer_AdaTTA.adat_lion import AdaTTALionOptimizer
from methods.base import TTAMethod
from methods.tent import softmax_entropy

logger = logging.getLogger(__name__)


class RDumb_OURS(TTAMethod):
    """RDumb_OURS: RDumb periodic reset + ETA weighted entropy + P-DORM optimizer."""

    def __init__(self, cfg, model, num_classes):
        # ---- RDumb / ETA hyper-parameters (same as methods/rdumb.py) ----
        self._reset_every = cfg.RDUMB.RESET_EVERY        # T: reset every T update steps
        self._h0_factor = cfg.RDUMB.H0_FACTOR            # H0 = h0_factor * ln(C)
        self._margin_d0 = cfg.RDUMB.MARGIN_D0            # eps: anti-redundancy threshold
        self._ema_momentum = cfg.RDUMB.EMA_MOMENTUM      # p_bar <- m*p_bar + (1-m)*mean(p)

        self._h0 = self._h0_factor * math.log(num_classes)  # paper: 0.4 * ln(C)
        self._updates = 0            # performed update steps (monotonic, never reset)
        self._mean_probs = None      # EMA of mean predictions (cleared on reset)

        super().__init__(cfg, model, num_classes)

        logger.info(
            f"[RDumb_OURS] reset_every={self._reset_every} update steps | "
            f"H0={self._h0:.3f} (=0.4*ln({num_classes})) | "
            f"margin_d0={self._margin_d0} | ema_momentum={self._ema_momentum} | "
            f"optimizer={type(self.optimizer).__name__}"
        )

    # ===================== Periodic Full Reset (RDumb) =====================

    def reset(self):
        """Reset model + optimizer to source state and clear the prediction EMA."""
        super().reset()
        self._mean_probs = None

    def _after_update(self):
        """Count one update step; perform the periodic full reset when due.

        The counter is monotonic (never reset by reset()) so the schedule is global,
        matching the reference implementation (performed_updates % T == 0).
        """
        self._updates += 1
        if self._reset_every > 0 and self._updates % self._reset_every == 0:
            logger.info(f"[RDumb_OURS] periodic full reset at update step {self._updates}")
            self.reset()

    # ===================== ETA-Style Weighted Entropy =====================

    def _update_mean_probs(self, old_probs, new_probs):
        """Running EMA of mean predictions (momentum 0.9/0.1 by default)."""
        if new_probs is None or new_probs.size(0) == 0:
            return old_probs
        new_mean = new_probs.mean(0)
        if old_probs is None:
            return new_mean.detach()
        return (self._ema_momentum * old_probs
                + (1.0 - self._ema_momentum) * new_mean).detach()

    def _weighted_entropy_loss(self, outputs, ids):
        """ETA-style weighted entropy (RDumb paper Eq. 1): mean over kept samples of
        H_i / exp(H_i − H0). Weights detached (frozen), matching the reference
        implementation (coeff = 1/exp(entropys.detach() − margin)).
        """
        entropys = softmax_entropy(outputs[ids])
        coeff = 1.0 / torch.exp(entropys.detach() - self._h0)
        return (entropys * coeff).mean(0)

    # ===================== Model Configuration =====================

    def configure_model(self):
        self.model.eval()  # eval mode to avoid stochastic depth in swin
        self.model.requires_grad_(False)
        # configure norm for updates: enable grad + force batch statistics
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
            elif isinstance(m, nn.BatchNorm1d):
                m.train()
                m.requires_grad_(True)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                m.requires_grad_(True)

    def collect_params(self):
        """Collect the affine scale + shift parameters from norm layers."""
        params = []
        names = []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for np_, p in m.named_parameters():
                    if np_ in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{np_}")
        return params, names

    # ===================== Optimizer (P-DORM injection) =====================

    def setup_optimizer(self):
        lr = self.cfg.OPTIM.LR
        weight_decay = getattr(self.cfg.OPTIM, 'WD', 0.0)
        opt_method = getattr(self.cfg.OPTIM, 'METHOD', 'Adam')

        # P-DORM hyperparameters (see adat_adam.py)
        beta_stat = getattr(self.cfg.OURS, 'ADATTA_BETA_STAT', 0.9)
        k_611 = getattr(self.cfg.OURS, 'ADATTA_K', 2.5)
        W_611 = getattr(self.cfg.OURS, 'ADATTA_W', 100)
        W_min_611 = getattr(self.cfg.OURS, 'ADATTA_W_MIN', 15)
        c_low_611 = getattr(self.cfg.OURS, 'ADATTA_C_LOW', 1.0)
        v_612 = getattr(self.cfg.OURS, 'ADATTA_V612', False)
        # parameter-count-aware per-layer threshold variant
        k_dyn = getattr(self.cfg.OURS, 'ADATTA_K_DYN', 'fixed')
        k_lambda = getattr(self.cfg.OURS, 'ADATTA_K_LAMBDA', 0.5)
        # sensor source: 'independent' EMA | reuse the optimizer's moments
        sensor_source = getattr(self.cfg.OURS, 'ADATTA_SENSOR_SOURCE', 'independent')

        if opt_method == 'Adam':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas = (beta1, 0.999)
            eps = getattr(self.cfg.OPTIM, 'EPS', 1e-8)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(
                f"[RDumb_OURS] P-DORM Adam | LR={lr}, Betas={betas}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}")

            return AdaTTAOptimizer(
                self.params,
                lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                tau_v=tau_v, beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
            )
        elif opt_method == 'SGD':
            momentum = getattr(self.cfg.OPTIM, 'MOMENTUM', 0.9)
            dampening = getattr(self.cfg.OPTIM, 'DAMPENING', 0.0)
            nesterov = getattr(self.cfg.OPTIM, 'NESTEROV', False)

            logger.info(
                f"[RDumb_OURS] P-DORM SGD | LR={lr}, Momentum={momentum}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}")

            return AdaTTASGDOptimizer(
                self.params,
                lr=lr, momentum=momentum, dampening=dampening,
                weight_decay=weight_decay, nesterov=nesterov,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
                # SGD reset spectrum (default 'hard' = production behavior)
                reset_mode=getattr(self.cfg.OURS, 'ADATTA_SGD_RESET_MODE', 'hard'),
                reset_alpha=getattr(self.cfg.OURS, 'ADATTA_SGD_RESET_ALPHA', 0.25),
                reset_cap_k=getattr(self.cfg.OURS, 'ADATTA_SGD_RESET_CAP_K', 1.0),
            )

        elif opt_method == 'RMSprop':
            alpha_rms = 0.99  # RMSprop smoothing constant (paper appendix)
            eps_rms = getattr(self.cfg.OPTIM, 'EPS', 1e-8)
            momentum = getattr(self.cfg.OPTIM, 'MOMENTUM', 0.9)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(
                f"[RDumb_OURS] P-DORM RMSprop | LR={lr}, Alpha={alpha_rms}, Momentum={momentum}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}")

            return AdaTTARMSpropOptimizer(
                self.params,
                lr=lr, alpha=alpha_rms, eps=eps_rms, momentum=momentum,
                weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                tau_v=tau_v, beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
            )

        elif opt_method == 'AdaBelief':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas_belief = (beta1, 0.999)
            eps_belief = 1e-16  # AdaBelief 0.2.0 default (paper appendix)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(
                f"[RDumb_OURS] P-DORM AdaBelief | LR={lr}, Betas={betas_belief}, eps={eps_belief}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}")

            return AdaTTAAdaBeliefOptimizer(
                self.params,
                lr=lr, betas=betas_belief, eps=eps_belief,
                weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                tau_v=tau_v, beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
            )

        elif opt_method == 'Lion':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas_lion = (beta1, 0.99)

            logger.info(
                f"[RDumb_OURS] P-DORM Lion | LR={lr}, Betas={betas_lion}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}")

            return AdaTTALionOptimizer(
                self.params,
                lr=lr, betas=betas_lion,
                weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
            )

        else:
            raise NotImplementedError(
                f"Unsupported OPTIM.METHOD for P-DORM: {opt_method!r} "
                f"(choices: Adam, SGD, RMSprop, AdaBelief, Lion)")

    # ===================== Adaptation Step =====================

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """One forward + backward adaptation step (ETA weighted entropy + P-DORM
        optimizer), then possibly a full model reset (RDumb)."""
        imgs_test = x[0]
        outputs = self.model(imgs_test)
        prob = outputs.softmax(1)
        entropy = softmax_entropy(outputs)

        # Stage 1: reliability filter — entropy < H0 = 0.4*ln(C)
        ids_e = torch.where(entropy < self._h0)[0]
        if ids_e.numel() == 0:
            self.optimizer.zero_grad()
            self._after_update()
            return outputs

        # Stage 2: anti-redundancy filter — |cos(p_i, p_bar)| < eps (EATA-C convention)
        if self._mean_probs is not None:
            cosine = F.cosine_similarity(
                self._mean_probs.unsqueeze(0), prob[ids_e], dim=1
            )
            ids_d = torch.where(torch.abs(cosine) < self._margin_d0)[0]
            if ids_d.numel() == 0:
                self.optimizer.zero_grad()
                self._after_update()
                return outputs
            ids = ids_e[ids_d]
        else:
            ids = ids_e

        loss = self._weighted_entropy_loss(outputs, ids)

        # Update running EMA of mean predictions (before backward, EATA-C convention)
        self._mean_probs = self._update_mean_probs(self._mean_probs, prob[ids])

        loss.backward()
        self.optimizer.step()       # P-DORM: per-layer reset on top
        self.optimizer.zero_grad()

        self._after_update()
        return outputs
