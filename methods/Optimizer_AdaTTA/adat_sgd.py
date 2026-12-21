import math
import torch
from torch.optim import Optimizer
from collections import deque


class AdaTTASGDOptimizer(Optimizer):
    """P-DORM optimizer (SGD + Momentum): Prediction-guided Dynamic Online Reset.

    Shares the trigger/hysteresis/window mechanism with the Adam variant; the
    executor differs:
      - Reset action: m <- R(b, g), no second moment (no tau_v).
      - Stage IV: standard momentum SGD (dampening, optional Nesterov).
      - Weight decay is coupled (grad += wd * p, applied before the sensor).
      - Direction sensor = independent fixed EMA (decoupled from the buffer).

    Args:
        params (iterable): parameters to optimize.
        lr (float): learning rate.
        momentum (float): momentum coefficient beta1.
        dampening (float): momentum dampening.
        weight_decay (float): coupled weight decay (added to the gradient).
        nesterov (bool): enable Nesterov momentum.
        k (float): trigger threshold coefficient (T_high = mu + k*sigma).
        W (int): background window length (per layer).
        W_min (int): minimum window fill before triggering (cold-start gate).
        c_low (float): re-arm coefficient (T_low = mu + c_low*sigma).
        beta_stat (float): EMA decay of the sensor statistics (E[C], Var[C]).
        norm_thresh (float): sensor cold-start threshold on its norm.
        sensor_source (str): 'independent' - dedicated EMA of gradients,
            unaffected by resets; 'optimizer' - reuse the momentum buffer
            exp_avg as sensor (rebuilt automatically after a reset).
        anomaly_mode (str): 'z' - standardized surprise score (default);
            'c' - raw cosine with lower-tail triggering (ablation).
        v_6_1_2 (bool): ablation variant - drop the armed/re-arm hysteresis
            and clear the Z-window (and mu/sigma) on trigger.
        k_dyn (str): parameter-count-aware per-layer threshold
            'fixed' | 'small' | 'large' | 'mid' | 'ends'
            (module-level rank-ECDF of numel).
        k_lambda (float): modulation amplitude for k_dyn (mean k preserved).
        reset_mode (str): SGD reset spectrum R(b, g) applied to the buffer
            before the standard update (which re-injects g itself):
            'hard' - R = 0 (default, production behavior);
            'soft' - R = alpha * b (gradual washout);
            'credirect' - R = min(||b||, cap_k*||g||/(1-beta)) * g_hat;
            'cproj' - R = [<b, g_hat>]_+ * g_hat (parallel component only).
        reset_alpha (float): alpha for reset_mode='soft'.
        reset_cap_k (float): cap coefficient for reset_mode='credirect'.
    """

    def __init__(self, params, lr=1e-3, momentum=0.9, dampening=0.0,
                 weight_decay=0.0, nesterov=False,
                 k=2.5, W=100, W_min=15, c_low=1.0,
                 beta_stat=0.9, norm_thresh=1e-6,
                 v_6_1_2=False, k_dyn='fixed', k_lambda=0.5,
                 sensor_source='independent', anomaly_mode='z',
                 reset_mode='hard', reset_alpha=0.25, reset_cap_k=1.0):

        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 <= beta_stat < 1.0:
            raise ValueError(f"Invalid beta_stat parameter: {beta_stat}")
        if not (0 < W and 0 < W_min <= W):
            raise ValueError(f"Require 0 < W_min <= W (got W={W}, W_min={W_min})")

        defaults = dict(lr=lr, momentum=momentum, dampening=dampening,
                        weight_decay=weight_decay, nesterov=nesterov,
                        k=k, W=W, W_min=W_min, c_low=c_low,
                        beta_stat=beta_stat, norm_thresh=norm_thresh)
        super(AdaTTASGDOptimizer, self).__init__(params, defaults)

        self.v_6_1_2 = bool(v_6_1_2)
        if k_dyn not in ('fixed', 'small', 'large', 'mid', 'ends'):
            raise ValueError(
                f"Invalid k_dyn: {k_dyn!r} (expected fixed|small|large|mid|ends)")
        self._k_dyn_mode = k_dyn
        # k0 = k is the family baseline of the dynamic threshold; the clip
        # bounds and the mean-calibration target shift with k0.
        self._k_base = float(k)
        if k_dyn != 'fixed' and not (0.5 <= self._k_base <= 8.0):
            raise ValueError(
                f"k_dyn={k_dyn!r} requires baseline k0 in [0.5, 8.0], got k={k}")
        _kl = float(k_lambda)
        if not (0.0 <= _kl <= 0.5):
            raise ValueError(
                f"Invalid k_lambda: {k_lambda!r} (requires 0 <= lambda <= 0.5)")
        self._k_lambda = _kl
        # The rank/mean calibration assumes a single network-wide param group.
        if k_dyn != 'fixed' and len(self.param_groups) != 1:
            raise ValueError(
                "k_dyn!=fixed requires a single param group (network-wide "
                f"rank/mean calibration), got {len(self.param_groups)} groups")
        if sensor_source not in ('independent', 'optimizer'):
            raise ValueError(
                f"Invalid sensor_source: {sensor_source!r} "
                "(expected 'independent' | 'optimizer')")
        self._sensor_source = sensor_source
        # SGD reset spectrum R(b, g): R must not inject g itself — the standard
        # update mul_(beta).add_(g) re-injects it (double-absorption trap).
        # 'hard' is the production per-layer zeroing.
        if reset_mode not in ('hard', 'soft', 'credirect', 'cproj'):
            raise ValueError(
                f"Invalid reset_mode: {reset_mode!r} "
                "(expected 'hard' | 'soft' | 'credirect' | 'cproj')")
        self._reset_mode = reset_mode
        self._reset_alpha = float(reset_alpha)
        self._reset_cap_k = float(reset_cap_k)
        if reset_mode == 'soft' and not (0.0 < self._reset_alpha < 1.0):
            raise ValueError(
                f"reset_mode='soft' requires 0 < alpha < 1, got {self._reset_alpha}")
        if reset_mode == 'credirect' and self._reset_cap_k <= 0.0:
            raise ValueError(
                f"reset_mode='credirect' requires cap_k > 0, got {self._reset_cap_k}")
        if anomaly_mode not in ('z', 'c'):
            raise ValueError(
                f"Invalid anomaly_mode: {anomaly_mode!r} (expected 'z' | 'c')")
        self._anomaly_mode = anomaly_mode
        self._k_dyn_cache = {}   # {id(group): {id(p): k_l}}, computed once

    def set_param_names(self, params, names):
        """Attach parameter names (required by k_dyn != 'fixed')."""
        self._param_names = {id(param): name for param, name in zip(params, names)}
        self._k_dyn_cache.clear()   # invalidate on re-binding

    # ------------------------------------------------------------------
    # Parameter-count-aware heterogeneous threshold (mirrors the Adam variant)
    #   k_l = clip(k0 + lambda*s(w_l) + b, k0-0.5, k0+0.5),  mean_l k_l = k0
    #   w_l: module-level rank-ECDF of numel (average rank on ties)
    #   s(w): small=2w-1 / large=1-2w / mid=6(w-1/2)^2-1/2 / ends=1/2-6(w-1/2)^2
    # ------------------------------------------------------------------
    def _get_k_dyn_map(self, group):
        if self._k_dyn_mode == 'fixed':
            return None
        gid = id(group)
        if gid not in self._k_dyn_cache:
            self._k_dyn_cache[gid] = self._build_k_dyn_map(group)
        return self._k_dyn_cache[gid]

    def _build_k_dyn_map(self, group):
        import bisect
        names = getattr(self, '_param_names', None)
        if names is None or any(id(p) not in names for p in group['params']):
            raise ValueError(
                "k_dyn!=fixed requires set_param_names() for ALL group params "
                "(module-level numel / weight-bias sharing); anonymous fallback "
                "disabled in dynamic mode")

        # Module-level numel: parameters of the same module share n_m = max numel
        mod_numel = {}
        for p in group['params']:
            mod = names[id(p)].rsplit('.', 1)[0]
            mod_numel[mod] = max(mod_numel.get(mod, 0), p.numel())

        s_sorted = sorted(mod_numel.values())
        M = len(mod_numel)

        mod_k = {}
        for mod, n in mod_numel.items():
            lo = bisect.bisect_left(s_sorted, n)
            hi = bisect.bisect_right(s_sorted, n)
            rank_avg = (lo + hi + 1) / 2.0         # 1-indexed average rank
            w = (rank_avg - 1) / (M - 1) if M > 1 else 0.5
            if self._k_dyn_mode == 'small':
                sc = 2.0 * w - 1.0
            elif self._k_dyn_mode == 'large':
                sc = 1.0 - 2.0 * w
            elif self._k_dyn_mode == 'mid':
                sc = 6.0 * (w - 0.5) ** 2 - 0.5
            elif self._k_dyn_mode == 'ends':
                sc = 0.5 - 6.0 * (w - 0.5) ** 2
            else:  # pragma: no cover - validated in __init__
                raise ValueError(f"unknown k_dyn mode: {self._k_dyn_mode}")
            mod_k[mod] = self._k_base + self._k_lambda * sc

        # Offset b by bisection so that the per-tensor mean of
        # clip(k0 + lambda*s + b, k0-0.5, k0+0.5) equals k0.
        mod_counts = {}
        for p in group['params']:
            mod = names[id(p)].rsplit('.', 1)[0]
            mod_counts[mod] = mod_counts.get(mod, 0) + 1

        def _mean_k(b):
            tot = num = 0
            for mod, c in mod_counts.items():
                kk = max(self._k_base - 0.5, min(self._k_base + 0.5, mod_k[mod] + b))
                tot += kk * c
                num += c
            return tot / num

        # lambda <= 0.5 keeps the unclipped k in [k0-0.5, k0+0.5]; _mean_k is
        # monotone, so the root lies in [-1, 1] and 40 bisection steps give
        # far more precision than the clip width.
        lo, hi = -1.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2.0
            if _mean_k(mid) < self._k_base:
                lo = mid
            else:
                hi = mid
        b = (lo + hi) / 2.0

        return {id(p): max(self._k_base - 0.5,
                           min(self._k_base + 0.5,
                               mod_k[names[id(p)].rsplit('.', 1)[0]] + b))
                for p in group['params']}

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']
            weight_decay = group['weight_decay']
            k = group['k']
            kdyn = self._get_k_dyn_map(group)   # None = fixed; else {id(p): k_l}
            W = group['W']
            W_min = group['W_min']
            c_low = group['c_low']
            beta_stat = group['beta_stat']
            norm_thresh = group['norm_thresh']
            eps = 1e-8
            eps_var_z = 1e-4        # epsilon in the Z-score denominator

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                # Coupled weight decay (applied before the sensor)
                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)

                state = self.state[p]

                # -- Initialize state --
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # 'independent' sensor keeps its own EMA; the 'optimizer'
                    # sensor reuses the momentum buffer (no extra state/memory).
                    if self._sensor_source == 'independent':
                        state['ema_grad'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['t_reset'] = 1
                    state['c_step'] = 0
                    state['E_c'] = torch.tensor(0.0, device=p.device)
                    state['V_c'] = torch.tensor(1e-4, device=p.device)
                    state['window'] = deque(maxlen=W)
                    state['armed'] = True
                    state['mu'] = 0.0
                    state['sigma'] = 0.0

                state['step'] += 1
                t = state['step']

                exp_avg = state['exp_avg']
                # Cross-mode checkpoint restore: an 'optimizer'-mode checkpoint
                # has no ema_grad; clone it from the buffer when switching.
                if self._sensor_source == 'independent' and 'ema_grad' not in state:
                    _src = state.get('exp_avg')
                    state['ema_grad'] = (_src.clone() if _src is not None else
                                         torch.zeros_like(p, memory_format=torch.preserve_format))
                # With the 'optimizer' sensor, Stage I runs before Stage IV and
                # naturally consumes m_{t-1}; a reset clears exp_avg, so the
                # sensor is rebuilt from scratch as well.
                if self._sensor_source == 'optimizer':
                    sensor = exp_avg
                else:
                    sensor = state['ema_grad']
                m_prev_norm = torch.norm(sensor, p=2)
                grad_norm = torch.norm(grad, p=2)
                E_c_prev = state['E_c']
                V_c_prev = state['V_c']
                c_step_prev = state['c_step']

                # -- Stage I: sensor --
                C_new = 0.0
                Z_l = 0.0
                use_vc = self._anomaly_mode == 'c'
                gated = True        # t = 1: no sensor evidence yet
                if t >= 2:
                    _denom = grad_norm.clamp_min(eps) * m_prev_norm.clamp_min(eps)
                    C_new = (torch.dot(grad.flatten(), sensor.flatten()) / _denom
                             ).clamp_(-1.0, 1.0).item()
                    if use_vc:
                        gated = bool(m_prev_norm < norm_thresh or t < 4)
                    else:
                        # cold-start gate: without sensor evidence, Z stays silent
                        gated = bool(m_prev_norm < norm_thresh or c_step_prev <= 1)
                    if not gated:
                        if use_vc:
                            Z_l = C_new      # score = raw cosine (lower tail)
                        else:
                            Z_l = (E_c_prev.item() - C_new) / (
                                math.sqrt(V_c_prev.item()) + eps_var_z)

                # -- Stage II: decision (consumes only pre-update statistics) --
                window = state['window']
                fill = len(window)
                mu_prev = state['mu']
                sigma_prev = state['sigma']
                k_eff = kdyn.get(id(p), k) if kdyn else k
                T_high = T_low = None
                if fill >= W_min:
                    T_high = mu_prev + k_eff * sigma_prev
                    T_low = mu_prev + c_low * sigma_prev

                trigger = False
                if fill >= W_min and not gated and T_high is not None:
                    if use_vc:
                        # lower-tail trigger: C < mu_C - k_eff*sigma_C
                        trigger = bool(C_new < mu_prev - k_eff * sigma_prev
                                       and (self.v_6_1_2 or state['armed']))
                    else:
                        # armed hysteresis: one trigger per re-arm
                        trigger = bool(Z_l > T_high
                                       and (self.v_6_1_2 or state['armed']))

                if trigger:
                    # Stage III: reset spectrum R(b, g); the standard update
                    # below re-injects g, so R acts on the buffer only.
                    if self._reset_mode == 'hard':
                        exp_avg.zero_()
                    elif self._reset_mode == 'soft':
                        exp_avg.mul_(self._reset_alpha)
                    elif self._reset_mode == 'credirect':
                        g_norm = grad.norm()
                        cap = self._reset_cap_k * g_norm / max(1.0 - momentum, 1e-8)
                        r = torch.minimum(exp_avg.norm(), cap)
                        exp_avg.copy_(r * grad / g_norm.clamp_min(1e-12))
                    else:  # 'cproj'
                        gh = grad / grad.norm().clamp_min(1e-12)
                        parallel = torch.sum(exp_avg * gh).clamp_min(0.0)
                        exp_avg.copy_(parallel * gh)
                    state['t_reset'] = t
                    if self.v_6_1_2:
                        # variant: clear the Z-window and reset mu/sigma; the
                        # triggering sample does not enter the new window
                        window.clear()
                        state['mu'] = 0.0
                        state['sigma'] = 0.0
                    else:
                        state['armed'] = False

                # -- Sensor statistics ledger (after the decision, unconditional) --
                if t >= 2 and not use_vc:
                    state['c_step'] += 1
                    if c_step_prev == 0:
                        E_c_new = C_new
                        V_c_new = 1e-4
                    else:
                        E_c_new = beta_stat * E_c_prev.item() + (1.0 - beta_stat) * C_new
                        s_t = (C_new - E_c_prev.item()) * (C_new - E_c_new)
                        V_c_new = beta_stat * V_c_prev.item() + (1.0 - beta_stat) * s_t
                    state['E_c'].fill_(E_c_new)
                    state['V_c'].fill_(V_c_new)

                # -- Background learning (window update) + re-arm, decoupled --
                if not trigger:
                    if not gated:
                        window.append(Z_l)
                        n = len(window)
                        mu = sum(window) / n
                        if n >= 2:
                            var = sum((x - mu) ** 2 for x in window) / (n - 1)  # ddof=1
                            sigma = math.sqrt(var)
                        else:
                            sigma = 0.0
                        state['mu'] = mu
                        state['sigma'] = sigma
                    if (not self.v_6_1_2 and not state['armed'] and fill >= W_min
                            and not gated and T_low is not None and Z_l <= T_low):
                        state['armed'] = True

                # -- Stage IV: momentum SGD --
                # torch 2.x _single_tensor_sgd initializes the buffer to grad on
                # the first step (no (1-dampening) scaling); the dampening
                # scaling kicks in from step 2. After a reset (m <- 0) the
                # buffer already exists, so the standard formula applies.
                if t == 1:
                    exp_avg.copy_(grad)
                else:
                    exp_avg.mul_(momentum).add_(grad, alpha=1.0 - dampening)
                if nesterov:
                    d_p = grad.add(exp_avg, alpha=momentum)
                else:
                    d_p = exp_avg
                p.data.add_(d_p, alpha=-lr)

                # -- Independent sensor EMA update (after the parameter update) --
                if self._sensor_source == 'independent':
                    sensor.copy_(momentum * sensor + (1.0 - momentum) * grad)

        return loss
