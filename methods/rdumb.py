"""
RDumb: A Simple Approach that Questions Our Progress in Continual Test-Time Adaptation
(Press, Schneider, Kümmerer, Bethge, NeurIPS 2023)
https://arxiv.org/abs/2306.05401

Core idea:
  Every T-th update step, reset the ENTIRE model (weights + optimizer state) back to
  its source (pre-adaptation) state, then continue adapting. Periodic full reset is
  the entire mechanism: it keeps the model from drifting / collapsing over long
  continual streams.

  Between resets, adaptation uses ETA-style weighted entropy (RDumb paper Eq. 1,
  "builds on the weighted entropy used in ETA"):
    - reliability filter:    keep samples with entropy H(p) < H0, H0 = 0.4 * ln(C)
    - anti-redundancy filter: keep samples with |cos(p_i, p̄)| < ε (ε = 0.05 in the
      paper; the reference repo cfgs/*/rdumb.yaml uses D_MARGIN: 0.4 — the literal
      0.05 is nearly unreachable on C=10 where cos ≥ 1/√C ≈ 0.316 for a uniform p̄),
      where p̄ is the running EMA of mean predictions
    - loss = mean over kept samples of H_i / exp(H_i − H0)   (Eq. 1, weights detached)

Implementation notes (deliberate choices, all consistent with this repo):
  - The reset counter counts update steps (forward_and_adapt calls) and is itself
    never reset (scheduling stays global) — same semantics as the reference
    implementation mariodoebler/test-time-adaptation (cfgs/*/rdumb.yaml:
    RESET_AFTER_NUM_UPDATES = 1000).
  - The reset happens AFTER the T-th update step; the outputs returned for that
    batch are the pre-reset (adapted) predictions — same as the reference.
  - The reset restores model weights AND optimizer state (base.reset()), and clears
    the prediction EMA — the EATA-C reset convention (methods/eata_c.py).
  - EMA momentum (default 0.9/0.1) and the abs(cos) redundancy filter follow this
    repo's EATA-C convention (methods/eata_c.py), not the EATA paper's variant.
  - The exp weighting 1/exp(H − H0) is detached (frozen weights), exactly like the
    reference implementation (eata.py: coeff = 1/exp(entropys.detach() − margin)).
"""

import logging
import math

import torch
import torch.nn.functional as F

from methods.tent import Tent, softmax_entropy

logger = logging.getLogger(__name__)


class RDumb(Tent):
    """RDumb: periodic full model reset + ETA-style weighted entropy adaptation."""

    def __init__(self, cfg, model, num_classes):
        # RDumb / ETA hyper-parameters (RDumb paper §3)
        self._reset_every = cfg.RDUMB.RESET_EVERY        # T: reset every T update steps
        self._h0_factor = cfg.RDUMB.H0_FACTOR            # H0 = h0_factor * ln(C)
        self._margin_d0 = cfg.RDUMB.MARGIN_D0            # ε: anti-redundancy threshold
        self._ema_momentum = cfg.RDUMB.EMA_MOMENTUM      # p̄ ← m·p̄ + (1−m)·mean(p)

        self._h0 = self._h0_factor * math.log(num_classes)  # paper: 0.4 * ln(C)
        self._updates = 0            # performed update steps (monotonic, never reset)
        self._mean_probs = None      # EMA of mean predictions (cleared on reset)

        super().__init__(cfg, model, num_classes)

        logger.info(
            f"[RDumb] reset_every={self._reset_every} update steps | "
            f"H0={self._h0:.3f} (=0.4·ln({num_classes})) | "
            f"margin_d0={self._margin_d0} | ema_momentum={self._ema_momentum}"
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
            logger.info(f"[RDumb] periodic full reset at update step {self._updates}")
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
        H_i / exp(H_i − H0).

        The weights are detached (frozen), matching the reference implementation
        (coeff = 1/exp(entropys.detach() − margin)): samples with lower entropy get
        higher weight, so the loss favours confident predictions without the weights
        themselves being differentiated.
        """
        entropys = softmax_entropy(outputs[ids])
        coeff = 1.0 / torch.exp(entropys.detach() - self._h0)
        return (entropys * coeff).mean(0)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """One forward + backward adaptation step (ETA weighted entropy), then
        possibly a full model reset (RDumb)."""
        imgs_test = x[0]
        outputs = self.model(imgs_test)
        prob = outputs.softmax(1)
        entropy = softmax_entropy(outputs)

        # Stage 1: reliability filter — entropy < H0 = 0.4·ln(C)
        ids_e = torch.where(entropy < self._h0)[0]
        if ids_e.numel() == 0:
            self.optimizer.zero_grad()
            self._after_update()
            return outputs

        # Stage 2: anti-redundancy filter — |cos(p_i, p̄)| < ε (EATA-C convention)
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
        self.optimizer.step()
        self.optimizer.zero_grad()

        self._after_update()
        return outputs
