import math
import torch
from torch.optim import Optimizer
from collections import deque


class AdaTTAOptimizer(Optimizer):
    """P-DORM optimizer (Adam): Prediction-guided Dynamic Online Reset of Moments.

    Per-layer mechanism on top of standard Adam (AdamW-style decoupled decay):
      Stage I  (Sensor):   cosine C between the current gradient and a
                           direction sensor (an independent gradient EMA, or
                           the first moment itself); surprise score
                           Z = (E[C] - C) / sqrt(Var[C]).
      Stage II (Decision): per-layer sliding window of background Z values;
                           trigger when Z > mu + k*sigma (armed hysteresis,
                           one shot per re-arm below mu + c_low*sigma).
      Stage III(Reset):    on trigger, discard the stale moment estimates of
                           that layer only: m <- 0, v <- tau_v * v.
      Stage IV (Update):   standard Adam step with a reset-aware bias
                           correction (prod_beta_s restarts at 1 after reset).

    Args:
        params (iterable): parameters to optimize.
        lr (float): learning rate.
        betas (Tuple[float, float]): (beta1, beta2) coefficients.
        eps (float): term added to the denominator.
        weight_decay (float): decoupled (AdamW-style) weight decay.
        k (float): trigger threshold coefficient (T_high = mu + k*sigma).
        W (int): background window length (per layer).
        W_min (int): minimum window fill before triggering (cold-start gate).
        c_low (float): re-arm coefficient (T_low = mu + c_low*sigma).
        tau_v (float): second-moment retention on reset (v <- tau_v * v).
        beta_stat (float): EMA decay of the sensor statistics (E[C], Var[C]).
        norm_thresh (float): sensor cold-start threshold on its norm.
        sensor_source (str): 'independent' - dedicated EMA of gradients,
            unaffected by resets; 'optimizer' - reuse the first moment
            exp_avg as sensor (rebuilt automatically after a reset).
        anomaly_mode (str): 'z' - standardized surprise score (default);
            'c' - raw cosine with lower-tail triggering (ablation).
        v_6_1_2 (bool): ablation variant - drop the armed/re-arm hysteresis
            and clear the Z-window (and mu/sigma) on trigger.
        k_dyn (str): parameter-count-aware per-layer threshold
            'fixed' | 'small' | 'large' | 'mid' | 'ends'
            (module-level rank-ECDF of log numel).
        k_lambda (float): modulation amplitude for k_dyn (mean k preserved).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, k=2.5, W=100, W_min=15, c_low=1.0,
                 tau_v=0.5, beta_stat=0.9, norm_thresh=1e-6,
                 sensor_source='independent', anomaly_mode='z',
                 v_6_1_2=False, k_dyn='fixed', k_lambda=0.5):

        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas}")
        if not 0.0 <= beta_stat < 1.0:
            raise ValueError(f"Invalid beta_stat parameter: {beta_stat}")
        if not (0 < W and 0 < W_min <= W):
            raise ValueError(f"Require 0 < W_min <= W (got W={W}, W_min={W_min})")
        if not 0.0 <= tau_v <= 1.0:
            raise ValueError(f"Invalid tau_v: {tau_v}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        k=k, W=W, W_min=W_min, c_low=c_low, tau_v=tau_v,
                        beta_stat=beta_stat, norm_thresh=norm_thresh)
        super(AdaTTAOptimizer, self).__init__(params, defaults)

        self.v_6_1_2 = bool(v_6_1_2)
        self.tau_v = float(tau_v)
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
    # Parameter-count-aware heterogeneous threshold (mirrors the SGD variant)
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
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
            k = group['k']
            kdyn = self._get_k_dyn_map(group)   # None = fixed; else {id(p): k_l}
            W = group['W']
            W_min = group['W_min']
            c_low = group['c_low']
            tau_v = group['tau_v']
            beta_stat = group['beta_stat']
            norm_thresh = group['norm_thresh']
            eps_var_z = 1e-4        # epsilon in the Z-score denominator

            for p in group['params']:
                if p.grad is None:
                    continue

                # Decoupled weight decay (AdamW-style)
                if weight_decay != 0:
                    p.data.mul_(1.0 - lr * weight_decay)

                grad = p.grad.data
                state = self.state[p]

                # -- Initialize state --
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Reset-aware bias-correction accumulator. A Python float
                    # survives Optimizer.load_state_dict without being cast to
                    # the parameter dtype (no accumulated rounding).
                    state['prod_beta_s'] = 1.0
                    state['t_reset'] = 1
                    # Direction-sensor statistics (never cleared by the executor)
                    state['c_step'] = 0
                    state['E_c'] = torch.tensor(0.0, device=p.device)
                    state['V_c'] = torch.tensor(1e-4, device=p.device)
                    # 'independent' sensor keeps its own EMA; the 'optimizer'
                    # sensor reuses exp_avg (no extra state/memory).
                    if self._sensor_source == 'independent':
                        state['ema_grad'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Per-layer background window of Z values
                    state['window'] = deque(maxlen=W)
                    state['armed'] = True
                    state['mu'] = 0.0
                    state['sigma'] = 0.0

                state['step'] += 1
                t = state['step']

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                # Cross-mode checkpoint restore: an 'optimizer'-mode checkpoint
                # has no ema_grad; clone it from exp_avg when switching.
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
                    # Stage III: reset this layer's moment estimates only
                    # (m <- 0, v <- tau_v * v, prod_beta_s <- 1.0)
                    exp_avg.zero_()
                    exp_avg_sq.mul_(tau_v)
                    state['prod_beta_s'] = 1.0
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

                # -- Stage IV: standard Adam update (reset-aware bias correction) --
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                state['prod_beta_s'] *= beta1

                # Same op order as torch.optim.AdamW (bit-identical without a
                # trigger): step_size uses the reset-local prod_beta_s.
                bias_correction_s = max(1.0 - state['prod_beta_s'], eps)
                bias_correction_v = max(1.0 - math.pow(beta2, t), eps)
                step_size = lr / bias_correction_s
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction_v)).add_(eps)
                p.data.addcdiv_(exp_avg, denom, value=-step_size)

                # -- Independent sensor EMA update (after the parameter update) --
                if self._sensor_source == 'independent':
                    sensor.copy_(beta1 * sensor + (1.0 - beta1) * grad)

        return loss
