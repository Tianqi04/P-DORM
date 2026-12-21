"""
EATA-C_OURS: EATA-C (Tan et al., 2025) + AdaTTA Optimizer

EATA-C: Uncertainty-Calibrated Test-Time Model Adaptation without Forgetting,
https://arxiv.org/abs/2403.11491

AdaTTA integration:
  - Replaces standard Adam/SGD optimizer with AdaTTAOptimizer/AdaTTASGDOptimizer
  - Provides gradient anomaly protection on top of EATA-C's dual filtering
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.jit

from methods.Optimizer_AdaTTA.adat_sgd import AdaTTASGDOptimizer
from methods.Optimizer_AdaTTA.adat_adam import AdaTTAOptimizer
from methods.Optimizer_AdaTTA.adat_rmsprop import AdaTTARMSpropOptimizer
from methods.Optimizer_AdaTTA.adat_adabelief import AdaTTAAdaBeliefOptimizer
from methods.Optimizer_AdaTTA.adat_lion import AdaTTALionOptimizer
from methods.base import TTAMethod

logger = logging.getLogger(__name__)


def forward_with_stochastic_depth(model, x, drop_ratio=0.2):
    """Forward pass with increased dropout for sub-network prediction."""
    def _set_dropout(m):
        if isinstance(m, nn.Dropout):
            m.p = drop_ratio
    model.apply(_set_dropout)
    return model(x)


class EATA_C_OURS(TTAMethod):
    """
    EATA-C_OURS: EATA-C + AdaTTA Optimizer.

    Adaptation logic per step:
      1. Dual filtering (entropy + cosine similarity)
      2. Sub-network consistency + min-max entropy
      3. Backward + AdaTTA optimizer step
    """

    def __init__(self, cfg, model, num_classes):
        self._margin_e0 = cfg.EATA_C.MARGIN_E0
        self._margin_d0 = cfg.EATA_C.MARGIN_D0
        self._stochastic_depth_ratio = cfg.EATA_C.STOCHASTIC_DEPTH_RATIO
        self._consistency_smooth_p = cfg.EATA_C.CONSISTENCY_SMOOTH_P
        self._entropy_alpha = cfg.EATA_C.ENTROPY_ALPHA

        self.current_model_probs = None

        logger.info(
            f"\U0001f9ee [EATA-C_OURS] Initialized "
            f"(margin_e0={self._margin_e0}, margin_d0={self._margin_d0})"
        )

        super().__init__(cfg, model, num_classes)

    # ===================== Running Probability EMA =====================

    @staticmethod
    def update_model_probs(old_probs, new_probs):
        if new_probs is None or new_probs.size(0) == 0:
            return old_probs
        new_mean = new_probs.mean(0)
        if old_probs is None:
            return new_mean.detach()
        return (0.9 * old_probs + 0.1 * new_mean).detach()

    def reset(self):
        super().reset()
        self.current_model_probs = None

    # ===================== Model Configuration =====================

    def configure_model(self):
        self.model.eval()
        self.model.requires_grad_(False)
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
        params = []
        names = []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for np_, p in m.named_parameters():
                    if np_ in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{np_}")
        return params, names

    # ===================== Optimizer (AdaTTA Injection) =====================

    def setup_optimizer(self):
        lr = self.cfg.OPTIM.LR
        weight_decay = getattr(self.cfg.OPTIM, 'WD', 0.0)
        opt_method = getattr(self.cfg.OPTIM, 'METHOD', 'Adam')

        # P-DORM hyperparameters (see methods/Optimizer_AdaTTA/adat_adam.py)
        beta_stat = getattr(self.cfg.OURS, 'ADATTA_BETA_STAT', 0.9)
        v_612 = getattr(self.cfg.OURS, 'ADATTA_V612', False)
        sensor_source = getattr(self.cfg.OURS, 'ADATTA_SENSOR_SOURCE', 'independent')

        # parameter-count-aware per-layer threshold: 'fixed'|'small'|'large'|'mid'|'ends'
        k_dyn = getattr(self.cfg.OURS, 'ADATTA_K_DYN', 'fixed')
        k_lambda = getattr(self.cfg.OURS, 'ADATTA_K_LAMBDA', 0.5)

        # anomaly-mode passthrough ('z' production | 'c' raw cosine)
        anomaly_mode = getattr(self.cfg.OURS, 'ADATTA_ANOMALY_MODE', 'z')

        if opt_method == 'Adam':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas = (beta1, 0.999)
            eps = getattr(self.cfg.OPTIM, 'EPS', 1e-8)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(f"[EATA-C_OURS] P-DORM Adam | LR={lr}, Betas={betas}")

            return AdaTTAOptimizer(
                self.params,
                lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                beta_stat=beta_stat, tau_v=tau_v, v_6_1_2=v_612,
                sensor_source=sensor_source,
            )

        elif opt_method == 'SGD':
            momentum = getattr(self.cfg.OPTIM, 'MOMENTUM', 0.9)
            dampening = getattr(self.cfg.OPTIM, 'DAMPENING', 0.0)
            nesterov = getattr(self.cfg.OPTIM, 'NESTEROV', False)

            logger.info(f"[EATA-C_OURS] P-DORM SGD | LR={lr}, Momentum={momentum}")

            return AdaTTASGDOptimizer(
                self.params,
                lr=lr, momentum=momentum, dampening=dampening,
                weight_decay=weight_decay, nesterov=nesterov,
                beta_stat=beta_stat, v_6_1_2=v_612,
                sensor_source=sensor_source,
            )

        elif opt_method == 'RMSprop':
            alpha_rms = 0.99  # RMSprop smoothing constant (paper appendix)
            eps_rms = getattr(self.cfg.OPTIM, 'EPS', 1e-8)
            momentum = getattr(self.cfg.OPTIM, 'MOMENTUM', 0.9)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(f"[EATA-C_OURS] P-DORM RMSprop | LR={lr}, Alpha={alpha_rms}, Momentum={momentum}, sensor={sensor_source}")

            return AdaTTARMSpropOptimizer(
                self.params,
                lr=lr, alpha=alpha_rms, eps=eps_rms, momentum=momentum,
                weight_decay=weight_decay,
                beta_stat=beta_stat, tau_v=tau_v, v_6_1_2=v_612,
                sensor_source=sensor_source,
            )

        elif opt_method == 'AdaBelief':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas_belief = (beta1, 0.999)
            eps_belief = 1e-16  # AdaBelief 0.2.0 default (paper appendix)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(f"[EATA-C_OURS] P-DORM AdaBelief | LR={lr}, Betas={betas_belief}, eps={eps_belief}, sensor={sensor_source}")

            return AdaTTAAdaBeliefOptimizer(
                self.params,
                lr=lr, betas=betas_belief, eps=eps_belief,
                weight_decay=weight_decay,
                beta_stat=beta_stat, tau_v=tau_v, v_6_1_2=v_612,
                sensor_source=sensor_source,
            )

        elif opt_method == 'Lion':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas_lion = (beta1, 0.99)

            logger.info(f"[EATA-C_OURS] P-DORM Lion | LR={lr}, Betas={betas_lion}, sensor={sensor_source}")

            return AdaTTALionOptimizer(
                self.params,
                lr=lr, betas=betas_lion,
                weight_decay=weight_decay,
                beta_stat=beta_stat, v_6_1_2=v_612,
                sensor_source=sensor_source,
            )

        else:
            raise NotImplementedError(
                f"Unsupported OPTIM.METHOD for P-DORM: {opt_method!r} "
                f"(choices: Adam, SGD, RMSprop, AdaBelief, Lion)")


    # ===================== Adaptation Step =====================
    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """One forward + backward adaptation with EATA-C filtering + AdaTTA."""
        imgs_test = x[0]
        y_full = self.model(imgs_test)
        prob_full = y_full.softmax(1)
        entropy_full = softmax_entropy(y_full)
        # Stage 1: Entropy filtering
        ids_e = torch.where(entropy_full < self._margin_e0)[0]
        if ids_e.numel() == 0:
            self.optimizer.zero_grad()
            return y_full
        # Stage 2: Cosine similarity filtering
        if self.current_model_probs is not None:
            cosine = F.cosine_similarity(
                self.current_model_probs.unsqueeze(0),
                prob_full[ids_e], dim=1,
            )
            ids_d = torch.where(torch.abs(cosine) < self._margin_d0)[0]
            if ids_d.numel() == 0:
                self.optimizer.zero_grad()
                return y_full
            ids = ids_e[ids_d]
        else:
            ids = ids_e
        if ids.numel() < 2:
            # BN(train) needs >= 2 samples; skip when filtering leaves batch=1 (observed on DomainNet)
            self.optimizer.zero_grad()
            return y_full
        # Sub-network forward
        y_sub = forward_with_stochastic_depth(
            self.model, imgs_test[ids], self._stochastic_depth_ratio,
        )
        prob_sub = y_sub.softmax(1)
        prob_full_sel = prob_full[ids].detach()
        # Consistency loss
        p_smooth = self._consistency_smooth_p
        prob_fuse = (prob_full_sel + (1 - p_smooth) * prob_sub) / (2 - p_smooth)
        consistency_loss = F.kl_div(prob_sub.log(), prob_fuse, reduction="batchmean")
        # Min-max entropy
        agree = (prob_sub.argmax(1) == prob_full_sel.argmax(1)).float()
        c = torch.where(agree > 0, 1.0, -1.0)
        entropy_sub = softmax_entropy(y_sub)
        entropy_loss = (c * entropy_sub).mean()
        loss = consistency_loss + self._entropy_alpha * entropy_loss
        self.current_model_probs = self.update_model_probs(
            self.current_model_probs, prob_full[ids]
        )
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return y_full
@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)
