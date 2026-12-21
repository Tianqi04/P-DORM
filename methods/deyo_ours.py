"""
DeYO_OURS: DeYO (Lee et al., 2024) + P-DORM optimizer

DeYO: Entropy is not Enough for Test-Time Adaptation,
https://arxiv.org/abs/2403.07366, https://whitesnowdrop.github.io/DeYO/

Integration:
  - Replaces the standard Adam/SGD optimizer with the P-DORM optimizer
  - Adds gradient-anomaly-protected moment resets on top of DeYO's
    PLPD-based sample filtering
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


class DEYO_OURS(TTAMethod):
    """DeYO (Lee et al., 2024) + P-DORM optimizer.

    Adaptation logic per step:
      1. Forward pass -> entropy + PLPD-based sample filtering
      2. Backward + P-DORM optimizer step
    """

    def __init__(self, cfg, model, num_classes):
        self._margin_ent = cfg.DEYO.MARGIN_ENT
        self._aug_type = cfg.DEYO.AUG_TYPE
        self._occlusion_size = cfg.DEYO.OCCLUSION_SIZE
        self._row_start = cfg.DEYO.ROW_START
        self._column_start = cfg.DEYO.COLUMN_START
        self._patch_len = cfg.DEYO.PATCH_LEN
        self._filter_plpd = cfg.DEYO.FILTER_PLPD
        self._plpd_threshold = cfg.DEYO.PLPD_THRESHOLD
        self._reweight_ent = cfg.DEYO.REWEIGHT_ENT
        self._reweight_plpd = cfg.DEYO.REWEIGHT_PLPD
        self._margin = cfg.DEYO.MARGIN

        logger.info(
            f"[DeYO_OURS] Initialized (aug={self._aug_type}, "
            f"margin_ent={self._margin_ent}, filter_plpd={self._filter_plpd})"
        )

        super().__init__(cfg, model, num_classes)

    # ===================== Perturbation =====================

    @torch.no_grad()
    def _perturb(self, x):
        """Apply perturbation to input images (occlusion / patch shuffle / pixel shuffle)."""
        x_prime = x.detach().clone()
        B, C, H, W = x_prime.shape

        if self._aug_type == 'occ':
            first_mean = x_prime.view(B, C, -1).mean(dim=2)
            fill_value = first_mean.unsqueeze(-1).unsqueeze(-1)
            rs = self._row_start
            cs = self._column_start
            os_ = self._occlusion_size
            x_prime[:, :, rs:rs+os_, cs:cs+os_] = fill_value

        elif self._aug_type == 'patch':
            ps = self._patch_len
            new_H = (H // ps) * ps
            new_W = (W // ps) * ps
            if new_H != H or new_W != W:
                x_prime = F.interpolate(x_prime, size=(new_H, new_W),
                                         mode='bilinear', align_corners=False)
                B, C, H, W = x_prime.shape

            nh, nw = H // ps, W // ps
            x_patches = x_prime.view(B, C, nh, ps, nw, ps)
            x_patches = x_patches.permute(0, 2, 4, 1, 3, 5).contiguous()
            x_patches = x_patches.view(B, nh * nw, C, ps, ps)

            perm_idx = torch.argsort(
                torch.rand(B, nh * nw, device=x_prime.device), dim=-1
            )
            x_patches = x_patches[
                torch.arange(B, device=x_prime.device).unsqueeze(-1), perm_idx
            ]

            x_prime = x_patches.view(B, nh, nw, C, ps, ps)
            x_prime = x_prime.permute(0, 3, 1, 4, 2, 5).contiguous()
            x_prime = x_prime.view(B, C, H, W)

        elif self._aug_type == 'pixel':
            perm = torch.randperm(H * W, device=x_prime.device)
            x_prime = x_prime.view(B, C, H * W)
            x_prime = x_prime[:, :, perm]
            x_prime = x_prime.view(B, C, H, W)

        else:
            raise ValueError(f"Unknown aug_type: {self._aug_type}")

        return x_prime

    # ===================== Model Configuration =====================

    def configure_model(self):
        """Configure model for DeYO adaptation (same as Tent)."""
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
        """Collect affine parameters from normalization layers."""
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
        """Set up the P-DORM optimizer (Adam or SGD variant)."""
        lr = self.cfg.OPTIM.LR
        weight_decay = getattr(self.cfg.OPTIM, 'WD', 0.0)
        opt_method = getattr(self.cfg.OPTIM, 'METHOD', 'Adam')

        # P-DORM hyperparameters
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
        # anomaly score: 'z' (standardized surprise, upper tail) | 'c' (raw cosine, lower tail)
        anomaly_mode = getattr(self.cfg.OURS, 'ADATTA_ANOMALY_MODE', 'z')

        if opt_method == 'Adam':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas = (beta1, 0.999)
            eps = getattr(self.cfg.OPTIM, 'EPS', 1e-8)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(
                f"[DeYO_OURS] P-DORM Adam | LR={lr}, Betas={betas}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}, sensor={sensor_source}, anomaly={anomaly_mode}"
            )

            optimizer = AdaTTAOptimizer(
                self.params, lr=lr, betas=betas, eps=eps,
                weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                tau_v=tau_v, beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
                anomaly_mode=anomaly_mode,
            )
        elif opt_method == 'SGD':  # SGD
            momentum = getattr(self.cfg.OPTIM, 'MOMENTUM', 0.9)
            dampening = getattr(self.cfg.OPTIM, 'DAMPENING', 0.0)
            nesterov = getattr(self.cfg.OPTIM, 'NESTEROV', False)
            logger.info(
                f"[DeYO_OURS] P-DORM SGD | LR={lr}, Momentum={momentum}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"sensor={sensor_source}, anomaly={anomaly_mode}"
            )
            optimizer = AdaTTASGDOptimizer(
                self.params, lr=lr, momentum=momentum, dampening=dampening,
                weight_decay=weight_decay, nesterov=nesterov,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
                anomaly_mode=anomaly_mode,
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
                f"[DeYO_OURS] P-DORM RMSprop | LR={lr}, Alpha={alpha_rms}, Momentum={momentum}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}, sensor={sensor_source}, anomaly={anomaly_mode}"
            )

            optimizer = AdaTTARMSpropOptimizer(
                self.params, lr=lr, alpha=alpha_rms, eps=eps_rms, momentum=momentum,
                weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                tau_v=tau_v, beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
                anomaly_mode=anomaly_mode,
            )

        elif opt_method == 'AdaBelief':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas_belief = (beta1, 0.999)
            eps_belief = 1e-16  # AdaBelief 0.2.0 default (paper appendix)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(
                f"[DeYO_OURS] P-DORM AdaBelief | LR={lr}, Betas={betas_belief}, eps={eps_belief}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}, sensor={sensor_source}, anomaly={anomaly_mode}"
            )

            optimizer = AdaTTAAdaBeliefOptimizer(
                self.params, lr=lr, betas=betas_belief, eps=eps_belief,
                weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                tau_v=tau_v, beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
                anomaly_mode=anomaly_mode,
            )

        elif opt_method == 'Lion':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas_lion = (beta1, 0.99)

            logger.info(
                f"[DeYO_OURS] P-DORM Lion | LR={lr}, Betas={betas_lion}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"sensor={sensor_source}, anomaly={anomaly_mode}"
            )

            optimizer = AdaTTALionOptimizer(
                self.params, lr=lr, betas=betas_lion,
                weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
                anomaly_mode=anomaly_mode,
            )

        else:
            raise NotImplementedError(
                f"Unsupported OPTIM.METHOD for P-DORM: {opt_method!r} "
                f"(choices: Adam, SGD, RMSprop, AdaBelief, Lion)")

        return optimizer

    # ===================== Adaptation Step =====================

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        One forward + backward adaptation step with DeYO filtering + P-DORM.
        Flow:
          1. Forward pass (clean) -> entropy
          2. Perturbation -> forward pass -> PLPD
          3. Filter + (optional) reweight
          4. Backward + P-DORM optimizer step
        """
        imgs_test = x[0]

        outputs = self.model(imgs_test)
        entropys = softmax_entropy(outputs)
        x_prime = self._perturb(imgs_test)
        with torch.no_grad():
            outputs_prime = self.model(x_prime)
        prob = outputs.softmax(1)
        prob_prime = outputs_prime.softmax(1)
        cls1 = prob.argmax(dim=1)
        plpd = torch.gather(prob, dim=1, index=cls1.reshape(-1, 1)) \
             - torch.gather(prob_prime, dim=1, index=cls1.reshape(-1, 1))
        plpd = plpd.reshape(-1)
        if self._filter_plpd:
            filter_ids = torch.where(
                (plpd > self._plpd_threshold) & (entropys < self._margin_ent)
            )
        else:
            filter_ids = torch.where(
                (plpd > -2.0) & (entropys < self._margin_ent)
            )
        entropys = entropys[filter_ids]
        plpd = plpd[filter_ids]
        if entropys.numel() == 0:
            # no sample passes the filter: skip adaptation for this batch
            self.optimizer.zero_grad()
            return outputs

        if self._reweight_ent > 0 or self._reweight_plpd > 0:
            coeff = (
                self._reweight_ent * (1.0 / torch.exp(entropys.detach() - self._margin))
                + self._reweight_plpd * (1.0 / torch.exp(-1.0 * plpd.detach()))
            )
            loss = (entropys * coeff).mean(0)
        else:
            loss = entropys.mean(0)

        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return outputs


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)
