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


class Tent_OURS(TTAMethod):
    """TENT (entropy minimization) equipped with the P-DORM optimizer."""

    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)

    def setup_optimizer(self):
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
                f"[Tent_OURS] P-DORM Adam | LR={lr}, Betas={betas}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}, sensor={sensor_source}, anomaly={anomaly_mode}")

            optimizer = AdaTTAOptimizer(
                self.params,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                k=k_611, W=W_611, W_min=W_min_611, c_low=c_low_611,
                tau_v=tau_v, beta_stat=beta_stat,
                v_6_1_2=v_612,
                k_dyn=k_dyn, k_lambda=k_lambda,
                sensor_source=sensor_source,
                anomaly_mode=anomaly_mode,
            )

        elif opt_method == 'SGD':
            momentum = getattr(self.cfg.OPTIM, 'MOMENTUM', 0.9)
            dampening = getattr(self.cfg.OPTIM, 'DAMPENING', 0.0)
            nesterov = getattr(self.cfg.OPTIM, 'NESTEROV', False)

            logger.info(
                f"[Tent_OURS] P-DORM SGD | LR={lr}, Momentum={momentum}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"sensor={sensor_source}, anomaly={anomaly_mode}")

            optimizer = AdaTTASGDOptimizer(
                self.params,
                lr=lr,
                momentum=momentum,
                dampening=dampening,
                weight_decay=weight_decay,
                nesterov=nesterov,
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
                f"[Tent_OURS] P-DORM RMSprop | LR={lr}, Alpha={alpha_rms}, Momentum={momentum}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}, sensor={sensor_source}, anomaly={anomaly_mode}")

            optimizer = AdaTTARMSpropOptimizer(
                self.params,
                lr=lr,
                alpha=alpha_rms, eps=eps_rms, momentum=momentum,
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
                f"[Tent_OURS] P-DORM AdaBelief | LR={lr}, Betas={betas_belief}, eps={eps_belief}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"tau_v={tau_v}, sensor={sensor_source}, anomaly={anomaly_mode}")

            optimizer = AdaTTAAdaBeliefOptimizer(
                self.params,
                lr=lr,
                betas=betas_belief, eps=eps_belief,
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
                f"[Tent_OURS] P-DORM Lion | LR={lr}, Betas={betas_lion}, "
                f"k={k_611}, W={W_611}, W_min={W_min_611}, c_low={c_low_611}, "
                f"sensor={sensor_source}, anomaly={anomaly_mode}")

            optimizer = AdaTTALionOptimizer(
                self.params,
                lr=lr,
                betas=betas_lion,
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

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x):
        """Forward and adapt model on batch of data.
        Measure entropy of the model prediction, take gradients, and update params.
        """
        imgs_test = x[0]

        outputs = self.model(imgs_test)
        loss = softmax_entropy(outputs).mean(0)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return outputs

    def collect_params(self):
        """Collect the affine scale + shift parameters from batch norms.

        Walk the model's modules and collect all batch normalization parameters.
        Return the parameters and their names.

        Note: other choices of parameterization are possible!
        """
        params = []
        names = []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for np, p in m.named_parameters():
                    if np in ['weight', 'bias']:  # weight is scale, bias is shift
                        params.append(p)
                        names.append(f"{nm}.{np}")
        return params, names

    def configure_model(self):
        """Configure model for use with tent."""
        # self.model.train()
        self.model.eval()  # eval mode to avoid stochastic depth in swin. test-time normalization is still applied
        # disable grad, to (re-)enable only what tent updates
        self.model.requires_grad_(False)
        # configure norm for tent updates: enable grad + force batch statisics
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)
                # force use of batch stats in train and eval modes
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
            elif isinstance(m, nn.BatchNorm1d):
                m.train()   # always forcing train mode in bn1d will cause problems for single sample tta
                m.requires_grad_(True)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                m.requires_grad_(True)


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)
