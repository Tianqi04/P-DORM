"""
EATA-C: Uncertainty-Calibrated Test-Time Model Adaptation without Forgetting
(Tan et al., 2025)

https://arxiv.org/abs/2403.11491

Core idea:
  - Extends EATA with uncertainty calibration via sub-network consistency.
  - Dual sample filtering: entropy (reliability) + cosine similarity (redundancy).
  - Sub-network forward with stochastic depth → consistency loss (KL).
  - Min-max entropy: increase entropy on disagreements, decrease on agreements.
  - Optional Fisher (EWC) regularization against catastrophic forgetting.

Vanilla version: uses standard Adam/SGD optimizer.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.jit

from methods.base import TTAMethod

logger = logging.getLogger(__name__)


def forward_with_stochastic_depth(model, x, drop_ratio=0.2):
    """
    Forward pass with increased dropout for sub-network prediction.
    This approximates stochastic depth by increasing Dropout probability.
    """
    def _set_dropout(m):
        if isinstance(m, nn.Dropout):
            m.p = drop_ratio
    model.apply(_set_dropout)
    return model(x)


class EATA_C(TTAMethod):
    """
    EATA-C: Uncertainty-Calibrated Test-Time Adaptation without Forgetting.

    Adaptation logic per step:
      1. Forward → entropy + cosine similarity dual filtering
      2. Sub-network forward (stochastic depth) → consistency loss
      3. Min-max entropy on filtered samples
      4. Backward + standard optimizer step

    Optimizer: uses base TTAMethod.setup_optimizer() → standard torch.optim.
    """

    def __init__(self, cfg, model, num_classes):
        # EATA-C hyper-parameters
        self._margin_e0 = cfg.EATA_C.MARGIN_E0
        self._margin_d0 = cfg.EATA_C.MARGIN_D0
        self._stochastic_depth_ratio = cfg.EATA_C.STOCHASTIC_DEPTH_RATIO
        self._consistency_smooth_p = cfg.EATA_C.CONSISTENCY_SMOOTH_P
        self._entropy_alpha = cfg.EATA_C.ENTROPY_ALPHA

        # Running average of model predictions (for redundancy filtering)
        self.current_model_probs = None

        logger.info(
            f"\U0001f9ee [EATA-C] Initialized "
            f"(margin_e0={self._margin_e0}, margin_d0={self._margin_d0})"
        )

        super().__init__(cfg, model, num_classes)

    # ===================== Running Probability EMA =====================

    @staticmethod
    def update_model_probs(old_probs, new_probs):
        """Update running average of model predictions (EMA)."""
        if new_probs is None or new_probs.size(0) == 0:
            return old_probs
        new_mean = new_probs.mean(0)
        if old_probs is None:
            return new_mean.detach()
        return (0.9 * old_probs + 0.1 * new_mean).detach()

    def reset(self):
        """Reset model, optimizer, and running probability EMA."""
        super().reset()
        self.current_model_probs = None

    # ===================== Model Configuration =====================

    def configure_model(self):
        """Configure model for EATA-C adaptation (same as Tent)."""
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

    # ===================== Adaptation Step =====================

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        One forward + backward adaptation step with EATA-C filtering.

        Flow:
          1. Forward → entropy filtering + cosine similarity filtering
          2. Sub-network forward (increased dropout) → consistency loss
          3. Min-max entropy (directional entropy based on prediction agreement)
          4. Backward + standard optimizer step
        """
        imgs_test = x[0]

        # Full model forward
        y_full = self.model(imgs_test)
        prob_full = y_full.softmax(1)
        entropy_full = softmax_entropy(y_full)

        # Stage 1: Filter by entropy (reliability)
        ids_e = torch.where(entropy_full < self._margin_e0)[0]
        if ids_e.numel() == 0:
            self.optimizer.zero_grad()
            return y_full

        # Stage 2: Filter by cosine similarity (redundancy)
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

        # Sub-network forward (increased dropout = stochastic depth approx.)
        y_sub = forward_with_stochastic_depth(
            self.model, imgs_test[ids], self._stochastic_depth_ratio,
        )
        prob_sub = y_sub.softmax(1)
        prob_full_sel = prob_full[ids].detach()

        # Consistency loss (KL between sub-network and fused prediction)
        p_smooth = self._consistency_smooth_p
        prob_fuse = (prob_full_sel + (1 - p_smooth) * prob_sub) / (2 - p_smooth)
        consistency_loss = F.kl_div(prob_sub.log(), prob_fuse, reduction="batchmean")

        # Min-max entropy: sign = +1 if agree, -1 if disagree
        agree = (prob_sub.argmax(1) == prob_full_sel.argmax(1)).float()
        c = torch.where(agree > 0, 1.0, -1.0)
        entropy_sub = softmax_entropy(y_sub)
        entropy_loss = (c * entropy_sub).mean()

        loss = consistency_loss + self._entropy_alpha * entropy_loss

        # Update running probability EMA
        self.current_model_probs = self.update_model_probs(
            self.current_model_probs, prob_full[ids]
        )

        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        return y_full


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)
