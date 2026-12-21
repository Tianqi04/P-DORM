"""
DeYO: Entropy is not Enough for Test-Time Adaptation — From the Perspective
      of Disentangled Factors (Lee et al., 2024)

https://arxiv.org/abs/2403.07366
https://whitesnowdrop.github.io/DeYO/

Core idea:
  - Standard entropy minimization can be unreliable under domain shift.
  - DeYO uses PLPD (Perturbation-based Likelihood of Predicted Difference)
    to measure sample reliability.
  - Three perturbation types: occlusion, patch shuffling, pixel shuffling.
  - Samples with high PLPD (large prediction change under perturbation)
    are considered unreliable and filtered out.

Vanilla version: uses standard Adam/SGD optimizer.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.base import TTAMethod

logger = logging.getLogger(__name__)


class DEYO(TTAMethod):
    """
    DeYO: Disentangled Factors for Test-Time Adaptation.

    Adaptation logic per step:
      1. Forward pass → compute entropy
      2. Forward pass on perturbed input → compute PLPD
      3. Filter samples by (PLPD > threshold) AND (entropy < margin)
      4. Optionally reweight samples by entropy and/or PLPD
      5. Backward + standard optimizer step
    """

    def __init__(self, cfg, model, num_classes):
        # DeYO hyper-parameters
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
            f"\U0001f9ee [DeYO] Initialized (aug={self._aug_type}, "
            f"margin_ent={self._margin_ent}, filter_plpd={self._filter_plpd})"
        )

        super().__init__(cfg, model, num_classes)

    # ===================== Perturbation =====================

    @torch.no_grad()
    def _perturb(self, x):
        """
        Apply perturbation to input images.

        Three types:
          - "occ"   : Replace a rectangular region with mean pixel value
          - "patch" : Shuffle image patches randomly
          - "pixel" : Shuffle all pixels randomly
        """
        x_prime = x.detach().clone()
        B, C, H, W = x_prime.shape

        if self._aug_type == 'occ':
            # Occlusion: fill a rectangle with channel-wise mean
            first_mean = x_prime.view(B, C, -1).mean(dim=2)  # (B, C)
            fill_value = first_mean.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
            rs = self._row_start
            cs = self._column_start
            os_ = self._occlusion_size
            x_prime[:, :, rs:rs+os_, cs:cs+os_] = fill_value

        elif self._aug_type == 'patch':
            ps = self._patch_len
            # Ensure dimensions are divisible by patch_len
            new_H = (H // ps) * ps
            new_W = (W // ps) * ps
            if new_H != H or new_W != W:
                x_prime = F.interpolate(x_prime, size=(new_H, new_W),
                                         mode='bilinear', align_corners=False)
                B, C, H, W = x_prime.shape

            nh, nw = H // ps, W // ps
            # (B, C, nh, ps, nw, ps) → (B, nh, nw, C, ps, ps)
            x_patches = x_prime.view(B, C, nh, ps, nw, ps)
            x_patches = x_patches.permute(0, 2, 4, 1, 3, 5).contiguous()
            x_patches = x_patches.view(B, nh * nw, C, ps, ps)

            # Per-sample patch shuffle
            perm_idx = torch.argsort(
                torch.rand(B, nh * nw, device=x_prime.device), dim=-1
            )
            x_patches = x_patches[
                torch.arange(B, device=x_prime.device).unsqueeze(-1), perm_idx
            ]

            # Reshape back
            x_prime = x_patches.view(B, nh, nw, C, ps, ps)
            x_prime = x_prime.permute(0, 3, 1, 4, 2, 5).contiguous()
            x_prime = x_prime.view(B, C, H, W)

        elif self._aug_type == 'pixel':
            # Global pixel shuffle (same permutation for all channels)
            perm = torch.randperm(H * W, device=x_prime.device)
            x_prime = x_prime.view(B, C, H * W)
            x_prime = x_prime[:, :, perm]  # same shuffle for all samples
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

    # ===================== Adaptation Step =====================

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        One forward + backward adaptation step with DeYO filtering.

        Flow:
          1. Forward pass on clean input → get logits, entropy
          2. Create perturbed input → forward pass → get PLPD
          3. Filter samples: PLPD > threshold AND entropy < margin
          4. (Optional) Reweight by entropy/PLPD
          5. Backward + standard optimizer step

        Args:
            x: list of input tensors [(B, C, H, W)]
        Returns:
            model outputs / logits
        """
        imgs_test = x[0]

        # Forward pass (clean)
        outputs = self.model(imgs_test)
        entropys = softmax_entropy(outputs)

        # Forward pass (perturbed) — no grad
        x_prime = self._perturb(imgs_test)
        with torch.no_grad():
            outputs_prime = self.model(x_prime)

        # PLPD:  Perturbation-based Likelihood of Predicted Difference
        prob = outputs.softmax(1)
        prob_prime = outputs_prime.softmax(1)
        cls1 = prob.argmax(dim=1)  # predicted class from clean
        plpd = torch.gather(prob, dim=1, index=cls1.reshape(-1, 1)) \
             - torch.gather(prob_prime, dim=1, index=cls1.reshape(-1, 1))
        plpd = plpd.reshape(-1)

        # Sample filtering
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
            # No reliable samples — forward but don't update
            self.optimizer.zero_grad()
            return outputs

        # Optional reweighting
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
