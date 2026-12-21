"""
BufferTTA — Test-Time Adaptation with Lightweight Buffer Layers.

Reference: "Buffer layers for Test-Time Adaptation" (NeurIPS 2025)
           https://github.com/hyeongyu-kim/Buffer_TTA

Core idea:
  Insert lightweight 1×1+3×3 conv correction branches (BufferLayers) after each
  ReLU activation in the model. Only the buffer parameters are updated at test time
  via entropy minimization; the backbone stays frozen, preventing catastrophic forgetting.

This implementation uses forward hooks to insert BufferLayers after each ReLU in a
model-agnostic way.
"""
import torch
import torch.nn as nn
import torch.jit
import logging

from methods.base import TTAMethod
from models.buffer_layers import inject_buffers, inject_buffers_frelu, inject_buffers_after_conv

logger = logging.getLogger(__name__)


class BufferTTA(TTAMethod):
    """
    BufferTTA: lightweight buffer layers + entropy minimization.
    Only buffer parameters are trainable (backbone frozen).
    Optionally also trains BN parameters (via cfg.BUFFER.WITH_BN).
    """
    def __init__(self, cfg, model, num_classes):
        # Insert BufferLayers BEFORE super().__init__, so the buffer params
        # are already on the model when configure_model/collect_params run.
        self.with_bn = getattr(cfg, 'BUFFER', None)
        self.with_bn = self.with_bn.WITH_BN if self.with_bn is not None else False
        alpha_init = getattr(cfg, 'BUFFER', None)
        alpha_init = alpha_init.ALPHA_INIT if alpha_init is not None else 1e-5

        # Try three strategies in order:
        #   1) nn.ReLU hooks (models that use nn.ReLU modules)
        #   2) F.relu monkey-patching (models using F.relu, e.g. RobustBench ResNeXt)
        #   3) Conv2d fallback (last resort)
        self._num_buffers = inject_buffers(model, alpha_init=alpha_init)
        if self._num_buffers == 0:
            self._num_buffers = inject_buffers_frelu(model, alpha_init=alpha_init)
        if self._num_buffers == 0:
            self._num_buffers = inject_buffers_after_conv(model, alpha_init=alpha_init)

        super().__init__(cfg, model, num_classes)

        logger.info(f"[BufferTTA] {self._num_buffers} buffers, with_bn={self.with_bn}, "
                     f"#params={len(self.params)}")

    # ── Core forward ────────────────────────────────────────────
    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """Forward → entropy minimization → backward → step."""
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

        # BN config (always force batch stats, optionally enable grad)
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
