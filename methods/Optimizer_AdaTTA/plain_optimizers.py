"""Plain (P-DORM-free) optimizer implementations used by the Pure arm of the
five-optimizer comparison (RMSProp with momentum, AdaBelief, and Lion).

Each class mirrors the official single-tensor update ordering and additionally
exposes ``rebuild_state(tau_v)`` - the same state-rebuild operator a P-DORM
reset applies - plus snapshot/restore helpers used by unit tests. Adam and SGD
in the Pure arm use the native ``torch.optim`` implementations.
"""

import math

import torch
from torch.optim import Optimizer

class PlainRMSpropM(Optimizer):
    """Plain RMSProp-Momentum: bit-for-bit mirror of the torch.optim.RMSprop single-tensor path
    (momentum>0, centered=False; foreach/capturable/differentiable forced off).

    torch 2.x _single_tensor_rmsprop ordering (momentum_buffer initialized to zeros,
    no SGD-style first-step exception; the buffer accumulates pre-conditioned gradients g/(sqrt(v)+eps)):
      square_avg.mul_(alpha).addcmul_(grad, grad, value=1-alpha)
      avg = square_avg.sqrt().add_(eps)
      buf.mul_(momentum).addcdiv_(grad, avg)     # b ← μ·b + g/avg
      p.add_(buf, alpha=-lr)                     # applies lr*b directly (no second division)
    State rebuild: b <- 0, v <- tau_v * v.
    """

    def __init__(self, params, lr=1e-3, alpha=0.99, eps=1e-8, momentum=0.9,
                 weight_decay=0.0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 < momentum < 1.0:
            raise ValueError(f"[PlainRMSpropM] require 0 < momentum < 1, got {momentum}")
        defaults = dict(lr=lr, alpha=alpha, eps=eps, momentum=momentum,
                        weight_decay=weight_decay,
                        centered=False, foreach=False, capturable=False,
                        differentiable=False, maximize=False)
        super().__init__(params, defaults)
        self._param_names = {}

    def set_param_names(self, params, names):
        self._param_names = {id(param): name for param, name in zip(params, names)}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            alpha = group['alpha']
            eps = group['eps']
            momentum = group['momentum']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['square_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['momentum_buffer'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['t_reset'] = 1
                state['step'] += 1

                square_avg = state['square_avg']
                buf = state['momentum_buffer']

                square_avg.mul_(alpha).addcmul_(grad, grad, value=1.0 - alpha)
                avg = square_avg.sqrt().add_(eps)
                buf.mul_(momentum).addcdiv_(grad, avg)
                p.data.add_(buf, alpha=-lr)

        return loss

    def rebuild_state(self, tau_v=0.5):
        """b <- 0, v <- tau_v * v (direction buffer and square avg handled separately)."""
        n_tensors, n_params = 0, 0
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                if len(state) == 0:
                    continue
                state['momentum_buffer'].zero_()
                state['square_avg'].mul_(tau_v)
                state['t_reset'] = state['step']
                n_tensors += 1
                n_params += p.numel()
        return n_tensors, n_params

    def state_snapshot(self):
        import copy
        return copy.deepcopy(self.state_dict())

    def state_restore(self, snapshot):
        # torch load_state_dict installs state tensors by reference (shallow copy) - deepcopy first,
        # so repeated restores are idempotent and later in-place rebuilds do not pollute the snapshot
        import copy
        self.load_state_dict(copy.deepcopy(snapshot))


class PlainAdaBelief(Optimizer):
    """Plain AdaBelief: bit-for-bit reproduction of the official 0.2.0 implementation
    (single reference implementation), frozen: weight_decouple=False, fixed_decay=False,
    rectify=False, amsgrad=False, eps=1e-16.

    **Single in-place eps accumulation (official L196)**: 0.2.0 has a single eps, and its
    first use is in-place: exp_avg_var.add_(eps) - eps accumulates into the stored
    belief variance, and the denominator then adds eps a second time on the new tensor:
      exp_avg.mul_(beta1).add_(grad, alpha=1-beta1)          # L184
      grad_residual = grad - exp_avg                          # L185
      exp_avg_var.mul_(beta2).addcmul_(r, r, value=1-beta2)   # L186
      exp_avg_var.add_(eps)                                   # L196 in-place, into the state!
      denom = (exp_avg_var.sqrt()/sqrt(bc2)).add_(eps)        # second eps (new tensor)
      p.addcdiv_(exp_avg, denom, value=-step_size), step_size = lr/bc1
    State rebuild: m <- 0, s <- tau_v * s, q_m <- 1.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-16,
                 weight_decay=0.0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._param_names = {}

    def set_param_names(self, params, names):
        self._param_names = {id(param): name for param, name in zip(params, names)}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                # weight_decouple=False -> coupled WD (official L173-174); no-op when wd=0
                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)

                state = self.state[p]
                if len(state) == 0:
                    state['step_v'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_var'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['q_m'] = 1.0
                    state['t_reset'] = 1
                state['step_v'] += 1
                t = state['step_v']

                exp_avg = state['exp_avg']
                exp_avg_var = state['exp_avg_var']

                # official L184-186 ordering
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                grad_residual = grad - exp_avg
                exp_avg_var.mul_(beta2).addcmul_(grad_residual, grad_residual,
                                                 value=1.0 - beta2)
                # official L196: single in-place eps accumulation into the belief state (every step)
                exp_avg_var.add_(eps)
                state['q_m'] *= beta1

                bias_correction1 = max(1.0 - state['q_m'], eps)
                bias_correction2 = max(1.0 - math.pow(beta2, t), eps)
                step_size = lr / bias_correction1
                denom = (exp_avg_var.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                p.data.addcdiv_(exp_avg, denom, value=-step_size)

        return loss

    def rebuild_state(self, tau_v=0.5):
        """m <- 0, s <- tau_v * s, q_m <- 1 (the accumulated eps term is kept, scaled by tau_v)."""
        n_tensors, n_params = 0, 0
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                if len(state) == 0:
                    continue
                state['exp_avg'].zero_()
                state['exp_avg_var'].mul_(tau_v)
                state['q_m'] = 1.0
                state['t_reset'] = state['step_v']
                n_tensors += 1
                n_params += p.numel()
        return n_tensors, n_params

    def state_snapshot(self):
        import copy
        return copy.deepcopy(self.state_dict())

    def state_restore(self, snapshot):
        # torch load_state_dict installs state tensors by reference (shallow copy) - deepcopy first,
        # so repeated restores are idempotent and later in-place rebuilds do not pollute the snapshot
        import copy
        self.load_state_dict(copy.deepcopy(snapshot))


class PlainLion(Optimizer):
    """Plain Lion: bit-for-bit mirror of lion-pytorch 0.0.7 (community port of the
    official ~70-line Google implementation) + the paper's closed-form update:
      update = sign(β1·m + (1-β1)·g);  p ← p - lr·update;  m ← β2·m + (1-β2)·g
    (the update uses the old m; the m update happens after the p update). No bias
    correction, no second moment, no first-step exception (m starts at 0); WD is decoupled (update_fn order), wd=0 in experiments.
    State rebuild: m <- 0 (the rebuilt current-step direction degenerates to sign(g)).
    """

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if not 0.0 < lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not all(0.0 <= b < 1.0 for b in betas):
            raise ValueError(f"Invalid beta parameter: {betas}")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._param_names = {}

    def set_param_names(self, params, names):
        self._param_names = {id(param): name for param, name in zip(params, names)}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['t_reset'] = 1
                state['step'] += 1

                exp_avg = state['exp_avg']

                # lion-pytorch update_fn ordering: decoupled wd scaling of p -> sign update -> m update
                if weight_decay != 0:
                    p.data.mul_(1 - lr * weight_decay)
                update = exp_avg.clone().mul_(beta1).add_(grad, alpha=1.0 - beta1).sign_()
                p.data.add_(update, alpha=-lr)
                exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)

        return loss

    def rebuild_state(self, tau_v=None):
        """m <- 0 (tau_v ignored; Lion has no second moment)."""
        n_tensors, n_params = 0, 0
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                if len(state) == 0:
                    continue
                state['exp_avg'].zero_()
                state['t_reset'] = state['step']
                n_tensors += 1
                n_params += p.numel()
        return n_tensors, n_params

    def state_snapshot(self):
        import copy
        return copy.deepcopy(self.state_dict())

    def state_restore(self, snapshot):
        # torch load_state_dict installs state tensors by reference (shallow copy) - deepcopy first,
        # so repeated restores are idempotent and later in-place rebuilds do not pollute the snapshot
        import copy
        self.load_state_dict(copy.deepcopy(snapshot))


# Lookup table for the plain optimizers shipped here. Adam and SGD in the
# Pure arm use the native torch.optim implementations instead.
PLAIN_OPTIMIZERS = {
    'RMSProp_M': PlainRMSpropM,
    'AdaBelief': PlainAdaBelief,
    'Lion': PlainLion,
}
