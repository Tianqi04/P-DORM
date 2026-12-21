import logging
import math
import os
import torch
from torch.optim import Optimizer
from collections import deque

logger = logging.getLogger(__name__)

# =============================================================
# P-DORM optimizer, AdaBelief variant: per-tensor Z-score triggered
# hard reset of optimizer state.
# =============================================================
#
# Structurally identical to the Adam variant (adat_adam.py): same per-tensor
# sensor, anomaly score, window and trigger logic. Only the executor differs:
#   - state: exp_avg m (first moment) + exp_avg_var s (belief variance)
#   - sensor: identical to Adam (psi = g, s = m_{t-1}, C = cos(g_t, m_{t-1}))
#   - reset action: m <- 0, s <- tau_v * s, q_m <- 1 (prod_beta_s)
#   - update: official AdaBelief 0.2.0 (frozen): weight_decouple=False (coupled
#     WD), rectify=False, amsgrad=False, eps=1e-16.
#     Single in-place eps accumulation (0.2.0, L196): exp_avg_var.add_(eps) runs
#     in place every step, so eps accumulates into the stored belief variance;
#     the denominator then adds eps once more on the freshly squared tensor.
#     Bit-identical ordering to the plain AdaBelief baseline (plain_optimizers.py).
#
# 'independent' sensor: ema_grad <- beta1*ema_grad + (1-beta1)*g (as in the Adam variant).
# =============================================================


class AdaTTAAdaBeliefOptimizer(Optimizer):
    """AdaTTA-6.1.x (Continual Test-Time Adaptation AdaBelief).

    Same args as the Adam variant (adat_adam.py); eps defaults to 1e-16 (AdaBelief 0.2.0 default).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-16,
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
        super(AdaTTAAdaBeliefOptimizer, self).__init__(params, defaults)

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
        self._last_trigger_info = {}

        _diag_on = enable_diagnostic or os.environ.get('ADATTA_DIAG', '0') == '1'
        if _diag_on:
            from methods.Optimizer_AdaTTA.diagnostics_611 import Monitor611
            tags = diagnostic_tags or {}
            self._diag_monitor = Monitor611(
                enabled=True,
                output_dir=diagnostic_output_dir or './diagnostic_logs',
                method=tags.get('method', 'unknown'),
                opt=tags.get('opt', 'AdaBelief'),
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
    # main step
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
            beta1, beta2 = group['betas']
            eps = group['eps']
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
                # weight decay: weight_decouple=False -> coupled (AdaBelief 0.2.0, L173-174)
                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)

                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_var'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['prod_beta_s'] = 1.0
                    state['t_reset'] = 1
                    state['c_step'] = 0
                    state['E_c'] = torch.tensor(0.0, device=p.device)
                    state['V_c'] = torch.tensor(1e-4, device=p.device)
                    if self._sensor_source == 'independent':
                        state['ema_grad'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['window'] = deque(maxlen=W)
                    state['armed'] = True
                    state['mu'] = 0.0
                    state['sigma'] = 0.0

                state['step'] += 1
                t = state['step']

                exp_avg = state['exp_avg']
                exp_avg_var = state['exp_avg_var']
                if self._sensor_source == 'independent' and 'ema_grad' not in state:
                    state['ema_grad'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                # 'optimizer' sensor = first moment m_{t-1} (stage I precedes stage IV)
                if self._sensor_source == 'optimizer':
                    sensor = exp_avg
                else:
                    sensor = state['ema_grad']
                m_prev_norm = torch.norm(sensor, p=2)
                grad_norm = torch.norm(grad, p=2)
                E_c_prev = state['E_c']
                V_c_prev = state['V_c']
                c_step_prev = state['c_step']

                # ---- Stage I: sensor (identical to Adam: psi = g) ----
                layer_id += 1
                C_new = 0.0
                Z_l = 0.0
                use_vc = self._anomaly_mode == 'c'
                gated = True
                if t >= 2:
                    _denom = grad_norm.clamp_min(eps) * m_prev_norm.clamp_min(eps)
                    C_new = (torch.dot(grad.flatten(), sensor.flatten()) / _denom
                             ).clamp_(-1.0, 1.0).item()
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
                        # reset action: m <- 0, s <- tau_v * s, q_m <- 1
                        exp_avg.zero_()
                        exp_avg_var.mul_(tau_v)
                        state['prod_beta_s'] = 1.0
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

                # ---- Stage IV: official AdaBelief 0.2.0 (rectify=False), bit-identical
                #      ordering to plain AdaBelief; on a trigger m/s/prod are rebuilt
                #      beforehand so g is absorbed exactly once ----
                # 0.2.0 L184-186 ordering: exp_avg first, then residual, then belief var
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                grad_residual = grad - exp_avg
                exp_avg_var.mul_(beta2).addcmul_(grad_residual, grad_residual,
                                                 value=1.0 - beta2)
                # 0.2.0 L196: single in-place eps accumulation into the belief state (every step)
                exp_avg_var.add_(eps)
                state['prod_beta_s'] *= beta1

                bias_correction_s = max(1.0 - state['prod_beta_s'], eps)
                bias_correction_v = max(1.0 - math.pow(beta2, t), eps)
                step_size = lr / bias_correction_s
                denom = (exp_avg_var.sqrt() / math.sqrt(bias_correction_v)).add_(eps)

                update_norm = 0.0
                if diag_on:
                    update_norm = (exp_avg / denom).mul_(step_size).norm().item()
                p.data.addcdiv_(exp_avg, denom, value=-step_size)

                # ---- independent directional sensor (after the parameter update) ----
                if self._sensor_source == 'independent':
                    sensor.copy_(beta1 * sensor + (1.0 - beta1) * grad)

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
