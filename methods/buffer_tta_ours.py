"""
BufferTTA + AdaTTA (OURS) — buffer layers with robust AdaTTA optimizer.

BufferTTA: lightweight conv correction branches after each ReLU.
AdaTTA: batch-size-aware anomaly detection prevents gradient corruption.

Together: buffer layers learn domain corrections while AdaTTA protects the
optimization from noisy/outlier gradients during online adaptation.
"""
import torch
import torch.nn as nn
import torch.jit
import logging

from methods.base import TTAMethod
from models.buffer_layers import inject_buffers, inject_buffers_frelu, inject_buffers_after_conv
from methods.Optimizer_AdaTTA.adat_sgd import AdaTTASGDOptimizer
from methods.Optimizer_AdaTTA.adat_adam import AdaTTAOptimizer
from methods.Optimizer_AdaTTA.adat_rmsprop import AdaTTARMSpropOptimizer
from methods.Optimizer_AdaTTA.adat_adabelief import AdaTTAAdaBeliefOptimizer
from methods.Optimizer_AdaTTA.adat_lion import AdaTTALionOptimizer

logger = logging.getLogger(__name__)


class BufferTTA_OURS(TTAMethod):
    """
    BufferTTA + AdaTTA: buffer layers + entropy minimization + AdaTTA optimizer.
    """
    def __init__(self, cfg, model, num_classes):
        # Insert BufferLayers BEFORE super().__init__
        self.with_bn = getattr(cfg, 'BUFFER', None)
        self.with_bn = self.with_bn.WITH_BN if self.with_bn is not None else False
        alpha_init = getattr(cfg, 'BUFFER', None)
        alpha_init = alpha_init.ALPHA_INIT if alpha_init is not None else 1e-5

        self._num_buffers = inject_buffers(model, alpha_init=alpha_init)
        if self._num_buffers == 0:
            self._num_buffers = inject_buffers_frelu(model, alpha_init=alpha_init)
        if self._num_buffers == 0:
            self._num_buffers = inject_buffers_after_conv(model, alpha_init=alpha_init)

        super().__init__(cfg, model, num_classes)

        logger.info(f"[BufferTTA_OURS] {self._num_buffers} buffers, with_bn={self.with_bn}, "
                     f"#params={len(self.params)}")

    # ── AdaTTA Optimizer ─────────────────────────────────────────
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

        if opt_method == 'Adam':
            beta1 = getattr(self.cfg.OPTIM, 'BETA', 0.9)
            betas = (beta1, 0.999)
            eps = getattr(self.cfg.OPTIM, 'EPS', 1e-8)
            tau_v = getattr(self.cfg.OURS, 'ADATTA_TAU_V', 0.5)

            logger.info(f"[BufferTTA_OURS] P-DORM Adam | LR={lr}, Betas={betas}, k_dyn={k_dyn}, k_lambda={k_lambda}, sensor={sensor_source}")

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

            logger.info(f"[BufferTTA_OURS] P-DORM SGD | LR={lr}, Momentum={momentum}, k_dyn={k_dyn}, k_lambda={k_lambda}, sensor={sensor_source}")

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

            logger.info(f"[BufferTTA_OURS] P-DORM RMSprop | LR={lr}, Alpha={alpha_rms}, Momentum={momentum}, sensor={sensor_source}")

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

            logger.info(f"[BufferTTA_OURS] P-DORM AdaBelief | LR={lr}, Betas={betas_belief}, eps={eps_belief}, sensor={sensor_source}")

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

            logger.info(f"[BufferTTA_OURS] P-DORM Lion | LR={lr}, Betas={betas_lion}, sensor={sensor_source}")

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


    # ── Core forward ────────────────────────────────────────────
    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """Forward → entropy minimization → backward → AdaTTA step."""
        imgs_test = x[0]
        outputs = self.model(imgs_test)
        loss = softmax_entropy(outputs).mean(0)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return outputs
    # ── Parameter management ────────────────────────────────────
    def collect_params(self):
        """Collect buffer params + optionally BN params."""
        params = []
        names = []
        for name, param in self.model.named_parameters():
            if 'buffer' in name and param.requires_grad:
                params.append(param)
                names.append(name)
        if self.with_bn:
            for nm, m in self.model.named_modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                    for np_, p in m.named_parameters():
                        if np_ in ['weight', 'bias']:
                            params.append(p)
                            names.append(f"{nm}.{np_}")
        return params, names
    def configure_model(self):
        """Freeze backbone, enable grad on buffer layers + optionally BN."""
        self.model.train()
        self.model.requires_grad_(False)
        # Enable buffer params
        for name, param in self.model.named_parameters():
            if 'buffer' in name:
                param.requires_grad_(True)
        # BN config
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
                if self.with_bn:
                    m.requires_grad_(True)
            elif isinstance(m, nn.BatchNorm1d):
                m.train()
                if self.with_bn:
                    m.requires_grad_(True)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                if self.with_bn:
                    m.requires_grad_(True)
@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)
