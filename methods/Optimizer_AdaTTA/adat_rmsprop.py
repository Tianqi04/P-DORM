import logging
import math
import os
import torch
from torch.optim import Optimizer
from collections import deque

logger = logging.getLogger(__name__)

# =============================================================
# P-DORM optimizer, RMSProp variant: per-tensor Z-score triggered
# hard reset of optimizer state.
# =============================================================
#
# Structurally identical to the Adam variant (adat_adam.py): same per-tensor
# sensor, anomaly score, window and trigger logic. Only the executor differs:
#   - state: square_avg v (second moment) + momentum_buffer b (direction buffer)
#   - update (standard torch RMSprop, momentum > 0, centered=False):
#       v <- alpha*v + (1-alpha)*g^2;  avg = sqrt(v)+eps;  b <- mu*b + g/avg;  p <- p - lr*b
#     (b accumulates pre-conditioned gradients and is applied as lr*b, matching
#      torch _single_tensor_rmsprop; the momentum buffer starts at zeros, with
#      no SGD-style first-step exception)
#   - sensor: b accumulates pre-conditioned gradients, so psi must be the
#     current-step pre-conditioned gradient:
#       psi_t = g/(sqrt(v_t^keep)+eps),  v_t^keep = alpha*v_{t-1} + (1-alpha)*g^2  (after absorbing g)
#       C = cos(psi_t, b_{t-1})
#   - reset action: b <- 0, v <- tau_v * v
#   - causal ordering: provisional evaluation (v not committed) - decision -
#     single update (the recurrence is rebuilt before the standard update so the
#     current gradient and psi are absorbed exactly once)
#   - weight decay is coupled (grad += wd*p, before the detector), as in torch RMSprop
#
# 'independent' sensor: ema_psi <- mu*ema_psi + (1-mu)*psi (same EMA carrier,
# the pre-conditioned gradient psi, as the optimizer-mode sensor).
# =============================================================


class AdaTTARMSpropOptimizer(Optimizer):
    """AdaTTA-6.1.x (Continual Test-Time Adaptation RMSProp-Momentum).

    Same args as the Adam variant (adat_adam.py: k/W/W_min/c_low/tau_v/beta_stat/
    shadow/v_6_1_2/k_dyn/k_lambda/sensor_source/anomaly_mode/diag_*), plus:
        lr, alpha (RMSprop smoothing, torch default 0.99), eps (1e-8),
        momentum (direction-buffer coefficient mu, torch default 0.9), weight_decay (coupled).
    """

    def __init__(self, params, lr=1e-3, alpha=0.99, eps=1e-8, momentum=0.9,
                 weight_decay=0.0,
                 k=2.5, W=100, W_min=15, c_low=1.0, tau_v=0.5,
                 beta_stat=0.9, norm_thresh=1e-6, shadow_mode=False,
                 v_6_1_2=False, k_dyn='fixed', k_lambda=0.5,
                 sensor_source='independent', anomaly_mode='z',
                 enable_diagnostic=False,
                 diagnostic_output_dir=None,
                 diagnostic_tags=None):

        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 < momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"Invalid alpha value: {alpha}")
        if not 0.0 <= beta_stat < 1.0:
            raise ValueError(f"Invalid beta_stat parameter: {beta_stat}")
        if not (0 < W and 0 < W_min <= W):
            raise ValueError(f"Require 0 < W_min <= W (got W={W}, W_min={W_min})")
        if not 0.0 <= tau_v <= 1.0:
            raise ValueError(f"Invalid tau_v: {tau_v}")

        defaults = dict(lr=lr, alpha=alpha, eps=eps, momentum=momentum,
                        weight_decay=weight_decay,
                        k=k, W=W, W_min=W_min, c_low=c_low, tau_v=tau_v,
                        beta_stat=beta_stat, norm_thresh=norm_thresh)
        super(AdaTTARMSpropOptimizer, self).__init__(params, defaults)

        self.shadow_mode = bool(shadow_mode)
        self.v_6_1_2 = bool(v_6_1_2)
        self.tau_v = float(tau_v)
        if k_dyn not in ('fixed', 'small', 'large', 'mid', 'ends'):
            raise ValueError(f"Invalid k_dyn: {k_dyn!r} (expected fixed|small|large|mid|ends)")
        self._k_dyn_mode = k_dyn
        self._k_base = float(k)
        if k_dyn != 'fixed' and not (1.0 <= self._k_base <= 8.0):
            raise ValueError(
                f"k_dyn={k_dyn!r} requires baseline k0 in [1.0, 8.0], got k={k}")
        _kl = float(k_lambda)
        if not (0.0 <= _kl <= 0.5):
            raise ValueError(
                f"Invalid k_lambda: {k_lambda!r} (Stage-1 requires 0 ≤ λ ≤ 0.5)")
        self._k_lambda = _kl
        if k_dyn != 'fixed' and len(self.param_groups) != 1:
            raise ValueError(
                "k_dyn!=fixed requires a single param group (network-wide rank/"
                f"mean calibration), got {len(self.param_groups)} groups")
        if sensor_source not in ('independent', 'optimizer'):
            raise ValueError(
                f"Invalid sensor_source: {sensor_source!r} "
                "(expected 'independent' [6.1.3] | 'optimizer' [6.1.4])")
        self._sensor_source = sensor_source
        if anomaly_mode not in ('z', 'c'):
            raise ValueError(
                f"Invalid anomaly_mode: {anomaly_mode!r} "
                "(expected 'z' [standardized score, upper tail] | 'c' [raw cosine, lower tail])")
        self._anomaly_mode = anomaly_mode
        self._k_dyn_cache = {}
        self._last_reset_ids = set()
        # diagnostics: (Z, T_high) of the tensors triggered in the most recent step
        self._last_trigger_info = {}

        _diag_on = enable_diagnostic or os.environ.get('ADATTA_DIAG', '0') == '1'
        if _diag_on:
            from methods.Optimizer_AdaTTA.diagnostics_611 import Monitor611
            tags = diagnostic_tags or {}
            self._diag_monitor = Monitor611(
                enabled=True,
                output_dir=diagnostic_output_dir or './diagnostic_logs',
                method=tags.get('method', 'unknown'),
                opt=tags.get('opt', 'RMSProp_M'),
                ds=tags.get('ds', 'cifar100c'),
                setting=tags.get('setting', 'continual'),
                W_max=W,
            )
        else:
            self._diag_monitor = None

    # =============================================================
    # diagnostic interface (same as the Adam variant)
    # =============================================================
    def set_diag_context(self, global_step, **kwargs):
        if self._diag_monitor is not None:
            self._diag_monitor.set_batch_context(global_step, **kwargs)

    def set_param_names(self, params, names):
        self._param_names = {id(param): name for param, name in zip(params, names)}
        self._k_dyn_cache.clear()

    def close_diag(self):
        if self._diag_monitor is not None:
            self._diag_monitor.close()

    def commit_empty_diag(self):
        if self._diag_monitor is not None:
            self._diag_monitor.commit_empty_batch()

    def get_last_reset_plan(self):
        return list(self._last_reset_ids)

    # =============================================================
    # parameter-count-aware per-layer threshold (identical to the Adam variant)
    # =============================================================
    def _get_k_dyn_map(self, group):
        if self._k_dyn_mode == 'fixed':
            return None
        gid = id(group)
        if gid not in self._k_dyn_cache:
            self._k_dyn_cache[gid] = self._build_k_dyn_map(group)
        return self._k_dyn_cache[gid]

    def _build_k_dyn_map(self, group):
        import bisect
        lam = self._k_lambda
        names = getattr(self, '_param_names', None)
        if names is None or any(id(p) not in names for p in group['params']):
            raise ValueError(
                "k_dyn!=fixed requires set_param_names() for ALL group params "
                "(module-level numel / weight-bias sharing); anonymous fallback "
                "disabled in dynamic mode")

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
            rank_avg = (lo + hi + 1) / 2.0
            w = (rank_avg - 1) / (M - 1) if M > 1 else 0.5
            if self._k_dyn_mode == 'small':
                sc = 2.0 * w - 1.0
            elif self._k_dyn_mode == 'large':
                sc = 1.0 - 2.0 * w
            elif self._k_dyn_mode == 'mid':
                sc = 6.0 * (w - 0.5) ** 2 - 0.5
            elif self._k_dyn_mode == 'ends':
                sc = 0.5 - 6.0 * (w - 0.5) ** 2
            else:  # pragma: no cover
                raise ValueError(f"unknown k_dyn mode: {self._k_dyn_mode}")
            mod_k[mod] = self._k_base + lam * sc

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

        lo, hi = -1.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2.0
            if _mean_k(mid) < self._k_base:
                lo = mid
            else:
                hi = mid
        b = (lo + hi) / 2.0

        p2mod = {}
        for p in group['params']:
            p2mod[id(p)] = names[id(p)].rsplit('.', 1)[0]
        return {pid: max(self._k_base - 0.5, min(self._k_base + 0.5, mod_k[mod] + b))
                for pid, mod in p2mod.items()}

    # =============================================================
    # main step: provisional evaluation - decision - single update
    # =============================================================
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._last_reset_ids = set()
        self._last_trigger_info = {}
        layer_id = 0

        for group in self.param_groups:
            lr = group['lr']
            alpha = group['alpha']
            eps = group['eps']
            momentum = group['momentum']
            weight_decay = group['weight_decay']
            k = group['k']
            kdyn = self._get_k_dyn_map(group)
            W = group['W']
            W_min = group['W_min']
            c_low = group['c_low']
            tau_v = group['tau_v']
            beta_stat = group['beta_stat']
            norm_thresh = group['norm_thresh']
            eps_var_z = 1e-4
            diag_on = self._diag_monitor is not None

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                # weight decay (coupled: grad += wd*p, before the detector, as in torch RMSprop)
                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)

                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['square_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['momentum_buffer'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['t_reset'] = 1
                    state['c_step'] = 0
                    state['E_c'] = torch.tensor(0.0, device=p.device)
                    state['V_c'] = torch.tensor(1e-4, device=p.device)
                    if self._sensor_source == 'independent':
                        state['ema_psi'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['window'] = deque(maxlen=W)
                    state['armed'] = True
                    state['mu'] = 0.0
                    state['sigma'] = 0.0

                state['step'] += 1
                t = state['step']

                square_avg = state['square_avg']
                buf = state['momentum_buffer']
                # defensive: re-create ema_psi if missing after a checkpoint restore (optimizer mode)
                if self._sensor_source == 'independent' and 'ema_psi' not in state:
                    state['ema_psi'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                # 'optimizer' sensor = momentum buffer b_{t-1} (stage I precedes stage IV
                # and consumes the old value; a reset zeroes the buffer and rebuilds the sensor)
                if self._sensor_source == 'optimizer':
                    sensor = buf
                else:
                    sensor = state['ema_psi']
                m_prev_norm = torch.norm(sensor, p=2)
                grad_norm = torch.norm(grad, p=2)
                E_c_prev = state['E_c']
                V_c_prev = state['V_c']
                c_step_prev = state['c_step']

                # ---- Stage I: sensor (psi = current-step pre-conditioned gradient) ----
                layer_id += 1
                C_new = 0.0
                Z_l = 0.0
                use_vc = self._anomaly_mode == 'c'
                gated = True
                if t >= 2:
                    # provisional (not committed): v_keep = alpha*v_{t-1} + (1-alpha)*g^2
                    v_keep = square_avg.mul(alpha).addcmul_(grad, grad, value=1.0 - alpha)
                    psi = grad / v_keep.sqrt().add_(eps)
                    _denom = psi.norm().clamp_min(eps) * m_prev_norm.clamp_min(eps)
                    C_new = (torch.dot(psi.flatten(), sensor.flatten()) / _denom
                             ).clamp_(-1.0, 1.0).item()
                    del v_keep, psi
                    if use_vc:
                        gated = bool(m_prev_norm < norm_thresh or t < 4)
                    else:
                        gated = bool(m_prev_norm < norm_thresh or c_step_prev <= 1)
                    if not gated:
                        if use_vc:
                            Z_l = C_new
                        else:
                            Z_l = (E_c_prev.item() - C_new) / (
                                math.sqrt(V_c_prev.item()) + eps_var_z)

                # ---- Stage II: decision (identical to the Adam variant) ----
                window = state['window']
                fill = len(window)
                mu_prev = state['mu']
                sigma_prev = state['sigma']
                k_eff = kdyn.get(id(p), k) if kdyn else k
                T_high = None
                T_low = None
                if fill >= W_min:
                    T_high = mu_prev + k_eff * sigma_prev
                    T_low = mu_prev + c_low * sigma_prev

                trigger = False
                if fill >= W_min and not gated and T_high is not None:
                    if use_vc:
                        if C_new < mu_prev - k_eff * sigma_prev \
                                and (self.v_6_1_2 or state['armed']):
                            trigger = True
                    else:
                        if Z_l > T_high and (self.v_6_1_2 or state['armed']):
                            trigger = True

                armed_prev = state['armed']
                if trigger:
                    self._last_reset_ids.add(id(p))
                    self._last_trigger_info[id(p)] = (
                        Z_l, None if use_vc else T_high)
                    if not self.shadow_mode:
                        # reset action: b <- 0, v <- tau_v * v (before the single update)
                        buf.zero_()
                        square_avg.mul_(tau_v)
                        state['t_reset'] = t
                    if self.v_6_1_2:
                        window.clear()
                        state['mu'] = 0.0
                        state['sigma'] = 0.0
                    else:
                        state['armed'] = False
                    if diag_on:
                        self._diag_monitor.log_reset_event(
                            layer_id=layer_id,
                            layer_name=self._param_names.get(id(p), f"L{layer_id}")
                            if hasattr(self, '_param_names') else f"L{layer_id}",
                            numel=p.numel(),
                            Z=Z_l,
                            T_high='' if use_vc else T_high,
                            T_low='' if use_vc else T_low,
                            k_eff=k_eff,
                            mu=mu_prev, sigma=sigma_prev, window_fill=fill,
                            armed_prev=armed_prev, C_new=C_new,
                            E_c_prev='' if use_vc else E_c_prev.item(),
                            mode='shadow' if self.shadow_mode else 'active',
                            tau=tau_v,
                            anomaly_mode=self._anomaly_mode, score=Z_l)

                # ---- incremental statistics update (after the decision, unconditional) ----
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

                # ---- no trigger: append to window + re-arm ----
                rearm = False
                if not trigger:
                    if not gated:
                        window.append(Z_l)
                        n = len(window)
                        mu = sum(window) / n
                        if n >= 2:
                            var = sum((x - mu) ** 2 for x in window) / (n - 1)
                            sigma = math.sqrt(var)
                        else:
                            sigma = 0.0
                        state['mu'] = mu
                        state['sigma'] = sigma
                    if (not self.v_6_1_2 and not state['armed'] and fill >= W_min
                            and not gated and T_low is not None and Z_l <= T_low):
                        state['armed'] = True
                        rearm = True

                # ---- Stage IV: standard torch RMSprop (single absorption of g/psi; on a
                #      trigger v is already tau_v-scaled and b zeroed beforehand) ----
                square_avg.mul_(alpha).addcmul_(grad, grad, value=1.0 - alpha)
                avg = square_avg.sqrt().add_(eps)
                buf.mul_(momentum).addcdiv_(grad, avg)
                update_norm = buf.norm().item() * lr if diag_on else 0.0
                p.data.add_(buf, alpha=-lr)

                # ---- independent psi sensor (after the parameter update) ----
                if self._sensor_source == 'independent':
                    # ema_psi <- mu*ema_psi + (1-mu)*psi_t (same carrier as the
                    # optimizer-mode sensor)
                    psi_t = grad / avg
                    state['ema_psi'].mul_(momentum).add_(psi_t, alpha=1.0 - momentum)
                    del psi_t

                # ---- diagnostics: per tensor ----
                if diag_on:
                    self._diag_monitor.log_layer(
                        layer_id=layer_id,
                        layer_name=self._param_names.get(id(p), f"L{layer_id}")
                        if hasattr(self, '_param_names') else f"L{layer_id}",
                        numel=p.numel(),
                        is_cold=1 if gated else 0,
                        c_step=state['c_step'],
                        C_new=C_new,
                        E_c_prev='' if use_vc else E_c_prev.item(),
                        V_c_prev='' if use_vc else V_c_prev.item(),
                        Z=Z_l,
                        anomaly_mode=self._anomaly_mode,
                        score=Z_l,
                        mu=mu_prev,
                        sigma=sigma_prev,
                        window_fill=fill,
                        T_high='' if use_vc else (T_high if T_high is not None else ''),
                        T_low='' if use_vc else (T_low if T_low is not None else ''),
                        k_eff=k_eff,
                        armed_prev=1 if armed_prev else 0,
                        reset=1 if trigger else 0,
                        rearm=1 if rearm else 0,
                        grad_norm=grad_norm.item(),
                        update_norm=update_norm,
                        m_norm_prev=m_prev_norm.item(),
                        r_norm_R1='',
                        r_norm_R05='',
                        r_norm_R0='',
                        r_vhat_R1='',
                        r_vhat_R05='',
                        r_vhat_R0='',
                    )

        if self._diag_monitor is not None:
            self._diag_monitor.commit_batch()

        return loss
