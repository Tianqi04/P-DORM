"""
BufferLayers — lightweight 1×1 + 3×3 conv correction branches.

Reference: "Buffer layers for Test-Time Adaptation" (NeurIPS 2025)
https://github.com/hyeongyu-kim/Buffer_TTA

BufferLayers are inserted after each ReLU activation in the model.
They provide a learnable residual correction:  output = act + α · buffer(act)
Only buffer parameters are trained during TTA; the backbone stays frozen.

Two insertion strategies:
  1. inject_buffers()        — hooks on nn.ReLU modules (works for torch.nn.ReLU models)
  2. inject_buffers_frelu()  — monkey-patches ResNeXtBottleneck.forward
                               (works for models using F.relu, e.g. RobustBench ResNeXt)
  3. inject_buffers_after_conv() — fallback: hooks after every Conv2d (last resort)
"""
import math
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

# Activation types that can follow Conv2d for buffer insertion
_ACTIVATION_TYPES = (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.ELU, nn.GELU, nn.SiLU)


class BufferLayer(nn.Module):
    """
    Lightweight correction branch: 1×1 conv + 3×3 conv (both depthwise-style channel-preserving).

    Input/Output shape: (B, C, H, W) → (B, C, H, W), channel count unchanged.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        # fixed combination scales (not learned, per original code)
        self.scale1 = 0.5
        self.scale2 = 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale1 * self.conv1(x) + self.scale2 * self.conv3(x)


# ──────────────────────────────────────────────────────────────────
#  Strategy 1: hook on nn.ReLU modules
# ──────────────────────────────────────────────────────────────────


def _find_conv_act_pairs_in_children(module, prefix=""):
    """
    Recursively walk named_children (not modules!) to preserve sequential ordering
    within each parent scope. Returns list of (activation_module, in_channels)
    for valid Conv2d → (BN/GN)? → Activation(ReLU/... ) patterns.
    """
    pairs = []
    children = list(module.named_children())

    i = 0
    while i < len(children):
        name, child = children[i]

        # CASE 1: Conv2d → look ahead for activation
        if isinstance(child, nn.Conv2d):
            channels = child.out_channels
            next_idx = i + 1
            # Skip optional BN/GN/Identity
            while next_idx < len(children):
                nxt_name, nxt_mod = children[next_idx]
                if isinstance(nxt_mod, (nn.BatchNorm2d, nn.BatchNorm1d,
                                        nn.GroupNorm, nn.LayerNorm,
                                        nn.Identity, nn.Dropout, nn.Dropout2d)):
                    next_idx += 1
                else:
                    break

            if next_idx < len(children):
                nxt_name, nxt_mod = children[next_idx]
                if isinstance(nxt_mod, _ACTIVATION_TYPES):
                    pairs.append((nxt_mod, channels))

        # CASE 2: Container module — recurse into it
        child_has_weight = any(
            isinstance(m, (nn.Conv2d, nn.Linear))
            for m in child.modules()
        )
        if child_has_weight:
            sub_pairs = _find_conv_act_pairs_in_children(child,
                                                         prefix=f"{prefix}.{name}" if prefix else name)
            pairs.extend(sub_pairs)

        i += 1

    return pairs


def _find_conv_relu_pairs(model):
    """
    Walk the model's children recursively and find Conv2d → (BN)? → Activation sequences.
    Returns list of (activation_module, in_channels) for valid insertion points.
    """
    pairs = _find_conv_act_pairs_in_children(model)
    # Dedup by module id (same module can appear through multiple paths)
    seen = set()
    unique_pairs = []
    for mod, ch in pairs:
        if id(mod) not in seen:
            seen.add(id(mod))
            unique_pairs.append((mod, ch))
    return unique_pairs


# ──────────────────────────────────────────────────────────────────
#  Strategy 1b: shared-ReLU Bottleneck (torchvision ResNet)
# ──────────────────────────────────────────────────────────────────


def _is_shared_relu_bottleneck(module):
    """
    True for torchvision-style Bottleneck blocks: conv1/bn1/conv2/bn2/conv3/bn3
    with a SINGLE shared ``self.relu`` called three times per forward.
    Hook-based injection on that shared ReLU would fire at all 3 call sites
    (64/128/256 channels at the first two) → channel-mismatch crash.
    Such blocks are handled by forward-patching instead.
    """
    attrs = ['conv1', 'bn1', 'conv2', 'bn2', 'conv3', 'bn3', 'relu']
    if not all(hasattr(module, a) for a in attrs):
        return False
    relu = module.relu
    if not isinstance(relu, (nn.ReLU, nn.ReLU6)):
        return False
    # ResNet-style bottleneck: expansion factor 4 (width → 4*width)
    try:
        return module.bn3.num_features == module.bn1.num_features * 4
    except Exception:
        return False


def _patch_shared_relu_bottleneck(module, alpha_init, device):
    """
    Forward-patch a torchvision-style Bottleneck: replace the shared-ReLU
    hook (impossible) with a single buffer applied right AFTER the
    post-residual ReLU — the only call site whose channel count is
    unambiguous (bn3.num_features). Matches the reference BufferTTA
    design (one correction branch per block, at the block output).

    Original forward (torchvision 0.14, same shared self.relu):
        out = self.conv1(x); out = self.bn1(out); out = self.relu(out)
        out = self.conv2(out); out = self.bn2(out); out = self.relu(out)
        out = self.conv3(out); out = self.bn3(out)
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out
    """
    channels = module.bn3.num_features
    module._buffer3 = BufferLayer(channels).to(device)
    module._alpha3 = nn.Parameter(torch.full((1,), alpha_init, device=device))

    def _patched_forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        # ── buffer after the post-residual ReLU (only unambiguous call site) ──
        out = out + self._buffer3(out) * self._alpha3
        return out

    module.forward = types.MethodType(_patched_forward, module)


def collect_shared_relu_bottlenecks(model):
    """
    Return all shared-ReLU Bottleneck modules (for pairs exclusion in
    inject_buffers, so the shared ReLU hook is never registered).
    """
    return [m for m in model.modules() if _is_shared_relu_bottleneck(m)]


def _find_buffer_host(model):
    """
    Find the module that should own the buffer containers (ModuleDict /
    ParameterDict of buffers + alphas).

    RobustBench ImageNet models are wrapped by ``normalize_model`` as
    ``nn.Sequential(OrderedDict([('normalize', ...), ('model', <net>)]))``.
    ``nn.Sequential.forward`` calls EVERY submodule in order, so registering
    the ModuleDict on the wrapper would crash at runtime with
    "ModuleDict is missing the required 'forward' function". Register the
    containers on the inner network instead (the ``model`` child), whose
    parameters are still visible to ``outer.named_parameters()``.
    """
    if isinstance(model, nn.Sequential):
        for name, child in model.named_children():
            if name == 'model':
                return child
    return model


def inject_buffers(model, alpha_init: float = 1e-5, verbose: bool = True):
    """
    Insert BufferLayer after each Conv → Activation pattern in the model.

    The buffer output is combined with the original activation via residual connection:
        out = act + α · buffer(act)

    Buffer layers and alphas are registered as submodules on the outermost model
    so they appear in ``model.parameters()`` / ``model.named_parameters()``.

    Returns the number of buffer layers inserted.
    """
    # Infer device from first model parameter, or default to CPU
    device = next(model.parameters()).device if list(model.parameters()) else torch.device('cpu')

    pairs = _find_conv_relu_pairs(model)

    # torchvision-style Bottleneck blocks use a SINGLE shared self.relu at 3
    # call sites per forward (conv1/conv2/post-residual). Hooking it fires at
    # all 3 sites: the first two receive small-channel activations while the
    # buffer was sized for the block output channel → RuntimeError
    # "expected input[.., 64, ..] to have 256 channels". Handle those blocks
    # by forward-patching (1 buffer at the post-residual ReLU) and exclude
    # their shared ReLU from hook-based pairs.
    shared_blocks = collect_shared_relu_bottlenecks(model)
    if shared_blocks:
        shared_relu_ids = {id(b.relu) for b in shared_blocks}
        pairs = [(m, ch) for m, ch in pairs if id(m) not in shared_relu_ids]
        for b in shared_blocks:
            _patch_shared_relu_bottleneck(b, alpha_init, device)
        if verbose:
            logger.info(f"[BufferTTA] Forward-patched {len(shared_blocks)} shared-ReLU "
                        f"Bottleneck blocks (1 buffer at post-residual ReLU each)")

    if not pairs:
        logger.warning("[BufferTTA] No Conv → Activation patterns found — buffers not inserted!")
        return 0

    buffer_modules = nn.ModuleDict()
    alpha_params = nn.ParameterDict()
    handles = []

    for idx, (act_mod, channels) in enumerate(pairs):
        buf = BufferLayer(channels).to(device)  # match model's device
        alpha = nn.Parameter(torch.full((1,), alpha_init, device=device))
        buf_name = f"buf_{idx}"
        alpha_name = f"alpha_{idx}"

        buffer_modules[buf_name] = buf
        alpha_params[alpha_name] = alpha

        # forward hook: out = act + α · buffer(act)
        def make_hook(b, a):
            def hook(_mod, _inp, out):
                return out + b(out) * a
            return hook

        handle = act_mod.register_forward_hook(make_hook(buf, alpha))
        handles.append(handle)

    # Register everything on the buffer host (inner net, not the
    # nn.Sequential normalize wrapper — see _find_buffer_host docstring)
    host = _find_buffer_host(model)
    host._buffer_layers = buffer_modules      # nn.ModuleDict → auto-tracked
    host._buffer_alphas = alpha_params         # nn.ParameterDict → auto-tracked
    host._buffer_hooks = handles

    n = len(pairs) + len(shared_blocks)
    if verbose:
        logger.info(f"[BufferTTA] Inserted {len(pairs)} hook buffers + "
                    f"{len(shared_blocks)} patched blocks = {n} BufferLayers "
                    f"(alpha_init={alpha_init})")

    return n


# ──────────────────────────────────────────────────────────────────
#  Strategy 2: monkey-patch ResNeXtBottleneck.forward for F.relu models
# ──────────────────────────────────────────────────────────────────


def _is_resnext_bottleneck(module):
    """Check if a module is a ResNeXtBottleneck-like block by its structure."""
    name = module.__class__.__name__
    if 'ResNeXt' in name or 'Bottleneck' in name:
        # Verify it has the expected attributes
        attrs = ['conv_reduce', 'bn_reduce', 'conv_conv', 'bn', 'conv_expand', 'bn_expand']
        return all(hasattr(module, a) for a in attrs)
    return False


def _inject_bottleneck_buffers(bottleneck, alpha_init, device):
    """
    Add BufferLayers to a single ResNeXtBottleneck module and monkey-patch its forward.

    Original forward (RobustBench):
        bottleneck = conv_reduce(x) → bn_reduce → F.relu
        bottleneck = conv_conv(bottleneck) → bn → F.relu
        bottleneck = conv_expand(bottleneck) → bn_expand
        return F.relu(residual + bottleneck)

    Patched forward (adds buffer after each F.relu):
        ... = F.relu(bn_reduce(...))
        ... = ... + buffer1(...) * alpha1   ← NEW
        ... = F.relu(bn(...))
        ... = ... + buffer2(...) * alpha2   ← NEW
    """
    channels_1 = bottleneck.bn_reduce.num_features
    channels_2 = bottleneck.bn.num_features

    bottleneck.buffer1 = BufferLayer(channels_1).to(device)
    bottleneck.alpha_buffer1 = nn.Parameter(torch.full((1,), alpha_init, device=device))
    bottleneck.buffer2 = BufferLayer(channels_2).to(device)
    bottleneck.alpha_buffer2 = nn.Parameter(torch.full((1,), alpha_init, device=device))

    # Monkey-patch this bottleneck's forward
    orig_forward = bottleneck.forward

    def _patched_forward(self, x):
        residual = x

        bottleneck = self.conv_reduce(x)
        bottleneck = F.relu(self.bn_reduce(bottleneck), inplace=True)
        # ── buffer #1 after ReLU ──
        bottleneck = bottleneck + self.buffer1(bottleneck) * self.alpha_buffer1

        bottleneck = self.conv_conv(bottleneck)
        bottleneck = F.relu(self.bn(bottleneck), inplace=True)
        # ── buffer #2 after ReLU ──
        bottleneck = bottleneck + self.buffer2(bottleneck) * self.alpha_buffer2

        bottleneck = self.conv_expand(bottleneck)
        bottleneck = self.bn_expand(bottleneck)

        if self.downsample is not None:
            residual = self.downsample(x)

        return F.relu(residual + bottleneck, inplace=True)

    bottleneck.forward = types.MethodType(_patched_forward, bottleneck)


def _inject_initial_buffer(model, alpha_init, device):
    """
    Inject buffer after the first conv→bn→ReLU in a CifarResNeXt-like model.

    Patches the top-level forward if a bn_1 attribute is found.

    Returns True if a buffer was injected.
    """
    for module in model.modules():
        if hasattr(module, 'bn_1') and hasattr(module, 'conv_1_3x3'):
            channels = module.bn_1.num_features
            module.buffer0 = BufferLayer(channels).to(device)
            module.alpha_buffer0 = nn.Parameter(torch.full((1,), alpha_init, device=device))

            # Patch forward to add buffer after the first ReLU
            orig_forward = module.forward

            def _patched_top_forward(self, x):
                x = self.conv_1_3x3(x)
                x = F.relu(self.bn_1(x), inplace=True)
                # ── buffer #0 after first ReLU ──
                x = x + self.buffer0(x) * self.alpha_buffer0
                x = self.stage_1(x)
                x = self.stage_2(x)
                x = self.stage_3(x)
                x = self.avgpool(x)
                x = x.view(x.size(0), -1)
                return self.classifier(x)

            module.forward = types.MethodType(_patched_top_forward, module)
            return True

    return False


def inject_buffers_frelu(model, alpha_init=1e-5, verbose=True):
    """
    Inject BufferLayers into models using F.relu (functional, not nn.ReLU).

    Works by:
      1. Finding ResNeXtBottleneck modules and monkey-patching their forward
      2. Injecting an initial buffer after conv_1_3x3 → bn_1 → F.relu

    This correctly places buffers AFTER the ReLU activation, matching the
    original Buffer_TTA paper's design.

    Returns the number of buffer layers inserted.
    """
    device = next(model.parameters()).device if list(model.parameters()) else torch.device('cpu')
    total = 0

    # Step 1: inject initial conv buffer
    if _inject_initial_buffer(model, alpha_init, device):
        total += 1
        if verbose:
            logger.info("[BufferTTA] Injected initial conv buffer (bn_1 → ReLU → buffer0)")

    # Step 2: inject per-bottleneck buffers
    bottleneck_count = 0
    for module in model.modules():
        if _is_resnext_bottleneck(module):
            _inject_bottleneck_buffers(module, alpha_init, device)
            bottleneck_count += 1
            total += 2  # 2 buffers per bottleneck

    if bottleneck_count > 0 and verbose:
        logger.info(f"[BufferTTA] Injected {2 * bottleneck_count} buffers across "
                     f"{bottleneck_count} bottleneck blocks (F.relu mode, alpha_init={alpha_init})")

    if total == 0:
        logger.warning("[BufferTTA] No ResNeXtBottleneck found — F.relu injection skipped!")

    return total


# ──────────────────────────────────────────────────────────────────
#  Strategy 3: fallback — insert buffers after every Conv2d
# ──────────────────────────────────────────────────────────────────


def _find_all_conv_modules(model):
    """Find all Conv2d modules for fallback buffer injection."""
    convs = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            convs.append((name, m))
    return convs


def inject_buffers_after_conv(model, alpha_init=1e-5, verbose=True):
    """
    Alternative: insert BufferLayer after each Conv2d.
    Used when no nn.ReLU modules exist (models using F.relu).
    Note: this places buffers pre-activation (not matching original design).
    """
    device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")
    convs = _find_all_conv_modules(model)

    if not convs:
        logger.warning("[BufferTTA] No Conv2d found either!")
        return 0

    buffer_modules = nn.ModuleDict()
    alpha_params = nn.ParameterDict()
    handles = []

    for idx, (conv_name, conv_mod) in enumerate(convs):
        channels = conv_mod.out_channels
        buf = BufferLayer(channels).to(device)
        alpha = nn.Parameter(torch.full((1,), alpha_init, device=device))
        buf_name = "buf_conv_" + str(idx)
        alpha_name = "alpha_conv_" + str(idx)

        buffer_modules[buf_name] = buf
        alpha_params[alpha_name] = alpha

        def make_hook(b, a):
            def hook(_mod, _inp, out):
                return out + b(out) * a
            return hook

        handle = conv_mod.register_forward_hook(make_hook(buf, alpha))
        handles.append(handle)

    host = _find_buffer_host(model)
    host._buffer_layers = buffer_modules
    host._buffer_alphas = alpha_params
    host._buffer_hooks = handles

    n = len(convs)
    if verbose:
        msg = "[BufferTTA] Inserted " + str(n) + " BufferLayers after Conv2d (fallback, alpha_init=" + str(alpha_init) + ")"
        logger.info(msg)
    return n
