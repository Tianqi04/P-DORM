"""
COME_OURS: COME (ICLR 2025) + AdaTTA Optimizer

COME: Test-time adaptation by Conservatively Minimizing Entropy,
https://github.com/BlueWhaleLab/COME, https://arxiv.org/abs/2501.15531

Core idea:
  - Replaces standard softmax entropy with "entropy of subjective opinion"
    from Dirichlet-based uncertainty modeling (Eq.6 + Eq.9).

AdaTTA integration:
  - Replaces standard Adam/SGD optimizer with AdaTTAOptimizer/AdaTTASGDOptimizer
  - Provides gradient anomaly protection on top of COME's conservative entropy
"""

import logging
import torch
import torch.nn as nn
import torch.jit

from methods.Optimizer_AdaTTA.adat_sgd import AdaTTASGDOptimizer
from methods.Optimizer_AdaTTA.adat_adam import AdaTTAOptimizer
from methods.Optimizer_AdaTTA.adat_rmsprop import AdaTTARMSpropOptimizer
from methods.Optimizer_AdaTTA.adat_adabelief import AdaTTAAdaBeliefOptimizer
from methods.Optimizer_AdaTTA.adat_lion import AdaTTALionOptimizer
from methods.base import TTAMethod

logger = logging.getLogger(__name__)


class COME_OURS(TTAMethod):
    """
    COME_OURS: COME (ICLR 2025) + AdaTTA Optimizer.

    Adaptation logic per step:
      1. Forward pass
      2. Compute entropy_of_opinion(logits)  (Dirichlet-based)
      3. Backward + AdaTTA optimizer step

    Optimizer: AdaTTAOptimizer (Adam variant) or AdaTTASGDOptimizer (SGD variant).
    """

    def __init__(self, cfg, model, num_classes):
        self.num_classes = num_classes
        super().__init__(cfg, model, num_classes)

    # ===================== Entropy of Opinion =====================

    @torch.jit.ignore
    def entropy_of_opinion(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Entropy of subjective opinion (Dirichlet-based).

        Follows Eq.(6) + Eq.(9) in the COME paper (ICLR 2025).

        Args:
            logits: raw logits from the classifier, shape (B, K)
        Returns:
            per-sample entropy, shape (B,)
        """
        # Eq.(9): normalize direction, detach norm
        norm = torch.norm(logits, p=2, dim=-1, keepdim=True)
        logits = logits / norm * norm.detach()

        K = self.num_classes
        exp_logits = torch.exp(logits)
        S = exp_logits.sum(dim=1, keepdim=True) + K

        belief = exp_logits / S                     # b_k
        uncertainty = K / S                         # u

        opinion = torch.cat([belief, uncertainty], dim=1)
        opinion = opinion.clamp_min(1e-7)

        entropy = -(opinion * torch.log(opinion)).sum(dim=1)
        return entropy

    # ===================== Model Configuration =====================

    def configure_model(self):
        """Configure model for COME adaptation (same as Tent)."""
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

    # ===================== Optimizer (AdaTTA Injection) =====================

    def setup_optimizer(self):
        """Set up the P-DORM optimizer (Adam or SGD variant)."""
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

            logger.info(f"[COME_OURS] P-DORM Adam | LR={lr}, Betas={betas}, sensor={sensor_source}")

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

            logger.info(f"[COME_OURS] P-DORM SGD | LR={lr}, Momentum={momentum}, sensor={sensor_source}")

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

            logger.info(f"[COME_OURS] P-DORM RMSprop | LR={lr}, Alpha={alpha_rms}, Momentum={momentum}, sensor={sensor_source}")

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

            logger.info(f"[COME_OURS] P-DORM AdaBelief | LR={lr}, Betas={betas_belief}, eps={eps_belief}, sensor={sensor_source}")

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

            logger.info(f"[COME_OURS] P-DORM Lion | LR={lr}, Betas={betas_lion}, sensor={sensor_source}")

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
        """
        One forward + backward adaptation step.
        Flow:
          1. Model forward
          2. Compute entropy_of_opinion (Dirichlet entropy)
          3. Backward + AdaTTA optimizer step
        Args:
            x: list of input tensors [(B, C, H, W)]
        Returns:
            model outputs / logits
        """
        imgs_test = x[0]
        outputs = self.model(imgs_test)
        loss = self.entropy_of_opinion(outputs).mean(0)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return outputs
