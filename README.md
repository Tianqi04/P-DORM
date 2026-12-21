# P-DORM: Parameter-Wise Dynamic Optimizer-State Reset for Test-Time Adaptation

![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C)

Official code for the ICLR 2027 paper **P-DORM: Parameter-Wise Dynamic Optimizer-State Reset for Test-Time Adaptation**.

> Test-time adaptation (TTA) adapts deployed models to unlabeled test streams by optimizing
> unsupervised objectives on incoming batches. These updates commonly rely on stateful optimizers
> that accumulate gradient history. P-DORM is a plug-and-play wrapper for such optimizers: it
> detects stale optimizer history online and resets the corresponding tensor-specific optimizer
> state, without reverting adapted model parameters or modifying the adaptation objective or
> network architecture.

📄 **Paper:** *P-DORM: Parameter-Wise Dynamic Optimizer-State Reset for Test-Time Adaptation* (ICLR 2027). OpenReview / arXiv links will be added here once available.

## News

- **P-DORM is accepted to ICLR 2027.** The official code is released in this repository.

## Highlights

- **Plug-and-play optimizer wrapper.** P-DORM plugs into any gradient-based TTA method and any of
  the five optimizer families studied in the paper: Adam, SGD (with momentum), RMSProp (with
  momentum), AdaBelief, and Lion. It requires no changes to the adaptation loss, network
  architecture, or data pipeline.
- **Directional Gradient Alignment Criterion.** For each parameter tensor, P-DORM compares the
  current gradient with the optimizer's own pre-update direction and standardizes the cosine
  alignment against tensor-specific online statistics, forming an anomaly score.
- **Parameter-Aware Threshold Allocation.** A per-tensor FIFO window of anomaly scores gives a
  background mean and standard deviation; the reset threshold uses a tensor-specific coefficient
  that is slightly lower for smaller modules and higher for larger modules while preserving the
  network-wide mean.
- **Optimizer-state reset only.** When a tensor triggers, P-DORM clears only that tensor's
  optimizer state (e.g. first moment and momentum buffer, with optional partial retention of the
  second moment for Adam-family optimizers). Model parameters are never reverted.
- **Broad evaluation.** The paper evaluates P-DORM on four datasets (CIFAR-10-C, CIFAR-100-C,
  ImageNet-C, DomainNet-126), six TTA methods (TENT, DeYO, CoME, BufferTTA, EATA-C, RDumb), five
  optimizer families, and five test-stream protocols (TTA, CTTA, GTTA, PTTA, and Mixed-domain TTA).

<p align="center">
  <img src="assets/figure1.png" alt="Optimizer-state reset across five optimizers" width="70%">
</p>

<p align="center"><em>
Figure 1 (paper): error rates of TENT on ImageNet-C under the CTTA setting with Pure, P-DORM, and
Boundary-Oracle across five optimizers. Lower is better. Boundary-Oracle is a diagnostic
intervention that receives the known domain boundaries and is not part of this repository.
</em></p>

## Method at a glance

For a trainable parameter tensor with current gradient $g^t$ and pre-update optimizer direction
$u^{t-1}$:

$$
C^t = \frac{\langle g^t, u^{t-1} \rangle}{\lVert g^t \rVert_2 \, \lVert u^{t-1} \rVert_2},
\qquad
Z^t = \frac{E^{t-1} - C^t}{\sqrt{V^{t-1}} + \varepsilon_{\mathrm{var}}},
$$

where $E$ and $V$ are exponential moving estimates of the alignment center and variance. The
anomaly score is standardized per tensor, because raw alignment has tensor-dependent location and
scale (see the paper and its appendix). A per-tensor FIFO window of non-triggering scores gives
background statistics $\mu, \sigma$, and a reset is triggered when

$$
n^{t-1} \ge W_{\min}
\quad \text{and} \quad
Z^t > \mu^{t-1} + k_l \sigma^{t-1},
$$

where $W_{\min}$ is the cold-start gate and $k_l$ is the parameter-aware threshold coefficient
($k_0 = 2.5$, $\lambda = 0.5$ by default). On a trigger, only the state of the triggered tensor is
reset; the model weights $\theta$ are kept. Defaults: $W = 100$, $W_{\min} = 15$,
$\tau_v = 0.5$ for Adam/RMSProp/AdaBelief (the TENT configs use $0.4$), and
$\varepsilon_{\mathrm{var}} = 10^{-4}$.

## Repository layout

```text
├── test_time.py                  # main entry point: run one evaluation
├── conf.py                       # YACS config (all hyperparameters & defaults)
├── utils.py                      # accuracy / per-domain evaluation helpers
├── requirements.txt
├── cfgs/                         # experiment configs (yaml)
│   ├── cifar10_c/  cifar100_c/  imagenet_c/  domainnet126/  domainnet126_vitb/
│   │   ├── <baseline>.yaml       # vanilla methods
│   │   ├── Ours_compare/*_ours.yaml  # same method + P-DORM optimizer
│   │   └── *_smoke.yaml          # tiny sanity-check configs (cifar10_c / imagenet_c)
├── methods/
│   ├── Optimizer_AdaTTA/
│   │   ├── adat_adam.py          # P-DORM optimizer (Adam variant)      ← core
│   │   ├── adat_sgd.py           # P-DORM optimizer (SGD variant)       ← core
│   │   ├── adat_rmsprop.py       # P-DORM optimizer (RMSprop variant)   ← core
│   │   ├── adat_adabelief.py     # P-DORM optimizer (AdaBelief variant) ← core
│   │   ├── adat_lion.py          # P-DORM optimizer (Lion variant)      ← core
│   │   └── plain_optimizers.py   # vanilla RMSprop/AdaBelief/Lion for the Pure arm
│   ├── base.py                   # shared TTA loop (forward_and_adapt, reset)
│   ├── tent_ours.py, deyo_ours.py, ...    # baselines integrated with P-DORM
│   └── tent.py, deyo.py, ...              # vanilla baselines
├── models/                       # backbone builders (torchvision / timm / DomainNet-126 ckpts)
├── datasets/                     # data loading for all benchmarks (incl. domain lists)
├── augmentations/                # augmentation transforms (used by the data pipeline)
├── robustbench/                  # vendored subset of RobustBench (model zoo / CIFAR-C loaders)
├── docs/lr_table.csv             # per-cell frozen learning rates for the paper's main tables
└── assets/figure1.png            # paper Figure 1
```

For every dataset directory, the Pure and P-DORM configs cover all six adaptation methods. The
ImageNet-C ViT-B/16 experiments reuse `cfgs/imagenet_c/` with `MODEL.ARCH` overridden on the
command line (see below). DomainNet-126 has both ResNet-50 (`cfgs/domainnet126/`) and ViT-B/16
(`cfgs/domainnet126_vitb/`) configs.

## Installation

```bash
conda create -n pdorm python=3.10 -y
conda activate pdorm

# Install a CUDA build of PyTorch for your system first, then:
pip install -r requirements.txt
```

No compiled extension is required; all core code runs on stock PyTorch.

## Data setup

By default the code reads data from `DATA_DIR = ../data` (override in the yaml or via the command
line). Datasets follow the standard directory conventions of the original benchmark releases:

| Config `CORRUPTION.DATASET` | Dataset | Expected layout under `DATA_DIR` |
|-----------------------------|---------|----------------------------------|
| `cifar10_c`  | CIFAR-10-C  | `CIFAR-10-C/<corruption>.npy` + `CIFAR-10-C/labels.npy` |
| `cifar100_c` | CIFAR-100-C | `CIFAR-100-C/<corruption>.npy` + `CIFAR-100-C/labels.npy` |
| `imagenet_c` | ImageNet-C  | `ImageNet-C/<corruption>/<severity>/<class>/*` |
| `domainnet126` | DomainNet-126 | `DomainNet-126/<domain>/...` |

Notes:

- CIFAR-10-C / CIFAR-100-C follow the standard RobustBench `.npy` release (one `.npy` per
  corruption with the five severities concatenated, plus `labels.npy`).
- ImageNet-C uses the 5,000-image RobustBench evaluation subset listed in
  `robustbench/data/imagenet_test_image_ids.txt` by default (`CORRUPTION.NUM_EX = -1`). Setting
  `CORRUPTION.NUM_EX >= 4999` switches to the full ImageNet validation list in
  `datasets/imagenet_list/imagenet_val_ids_50k.txt`.
- Domain image lists for DomainNet-126 and ImageNet-D are already included under
  `datasets/*_lists/`. Each DomainNet-126 line is `<relative_path> <label>` under
  `DATA_DIR/DomainNet-126/`.

### Source checkpoints

`CKPT_DIR` defaults to `../ckpt`.

| Evaluation | Source model | Checkpoint |
|------------|--------------|------------|
| CIFAR-10-C | WideResNet-28-10 (`MODEL.ARCH: Standard`) | `../ckpt/cifar10/corruptions/natural.pt.tar` (Hendrycks et al. standard WRN-28-10 checkpoint) |
| CIFAR-100-C | AugMix ResNeXt-29 (`Hendrycks2020AugMix_ResNeXt`) | downloaded automatically to `<CKPT_DIR>/cifar100/corruptions/Hendrycks2020AugMix_ResNeXt.pt`, or pre-place it for offline machines |
| ImageNet-C (ResNet-50) | torchvision `resnet50` (`IMAGENET1K_V1`) | downloaded automatically by torchvision |
| ImageNet-C (ViT-B/16) | timm `vit_base_patch16_224.augreg_in21k_ft_in1k` | loaded from `<CKPT_DIR>/vit_base_patch16_224.augreg_in21k_ft_in1k.pth` if present, otherwise downloaded by timm |
| DomainNet-126 (ResNet-50) | Real-domain ResNet-50 (AdaContrast; Chen et al., 2022) | `../ckpt/domainnet126/best_real_2020.pth` |
| DomainNet-126 (ViT-B/16) | Self-trained ViT-B/16 (see the paper's implementation appendix) | `../ckpt/domainnet126_vitb/best_real_vitb16_2020.pth` |

## Running

Every experiment is a single config file evaluated by one command. Command-line options after the
config path override fields in the YAML (standard YACS `merge_from_list` syntax):

```bash
python test_time.py --cfg cfgs/cifar10_c/Ours_compare/tent_ours.yaml
```

To switch a run between the vanilla and the P-DORM version of a method, pick the matching yaml:
e.g. `cfgs/cifar10_c/tent.yaml` (vanilla Tent) vs.
`cfgs/cifar10_c/Ours_compare/tent_ours.yaml` (Tent + P-DORM).

A fast end-to-end sanity check (single corruption type, a few dozen/hundred batches) is provided by
the smoke configs:

```bash
python test_time.py --cfg cfgs/cifar10_c/rdumb_smoke.yaml
python test_time.py --cfg cfgs/cifar10_c/rdumb_ours_smoke.yaml
python test_time.py --cfg cfgs/imagenet_c/Ours_compare/tent_ours_smoke.yaml
```

The optimizer family is `OPTIM.METHOD`, with five choices matching the paper's optimizer
comparison: `Adam` (default), `SGD`, `RMSprop`, `AdaBelief`, `Lion`. Both arms instantiate the
matching optimizer automatically — the P-DORM arm uses the corresponding P-DORM variant, and the
vanilla arm uses the native `torch.optim` implementation for Adam/SGD and the faithful single-tensor
reproductions in `methods/Optimizer_AdaTTA/plain_optimizers.py` for RMSprop/AdaBelief/Lion.
Override from the command line, e.g.:

```bash
python test_time.py --cfg cfgs/cifar10_c/Ours_compare/tent_ours.yaml OPTIM.METHOD Lion
```

Notes on optimizer hyperparameters used in the paper:

- Adam: `(beta1, beta2) = (0.9, 0.999)`, `eps = 1e-8`.
- SGD: momentum `0.98`, Nesterov updates, zero dampening — pass `OPTIM.MOMENTUM 0.98` (the global
  default is `0.9`, which is also the momentum used by RMSProp in the paper's five-optimizer
  comparison).
- RMSprop: squared-gradient decay `0.99`, `eps = 1e-8`, momentum `0.9`, no centering.
- AdaBelief: `(0.9, 0.999)`, `eps = 1e-16`.
- Lion: `(0.9, 0.99)`.
- Weight decay is `0.0` and every run performs one optimizer update per batch.

## Reproducing the paper's main tables

### Test-stream protocols

The protocol is selected by `SETTING` (the YAML files default to `continual`, i.e. CTTA):

| Protocol | `SETTING` | Extra command-line options |
|----------|-----------|----------------------------|
| TTA (reset each shift) | `reset_each_shift` | — |
| CTTA (continual) | `continual` | — |
| GTTA (gradual) | `gradual` | severity schedule `1→2→3→4→5→4→3→2→1` is applied automatically per corruption when a single severity `[5]` is configured |
| PTTA (correlated) | `correlated` | `TEST.ALPHA_DIRICHLET 0.3` for CIFAR-10-C; `0.1` for CIFAR-100-C, ImageNet-C, DomainNet-126 |
| Mixed-domain TTA | `mixed_domains` | — |

DomainNet-126 does not have GTTA (no ordered severity axis). Additional correlated variants
(`mixed_domains_correlated`, `gradual_correlated`, `reset_each_shift_correlated`) are also accepted
by `test_time.py`.

### Frozen learning rates

Main-table numbers in the paper are five-seed means. For every
`(dataset, backbone, optimizer, method, test stream)` cell, **the Pure and P-DORM arms share a
single frozen learning rate**, and the value depends on the cell. The complete 336-cell table used
for the paper's main results is provided as [`docs/lr_table.csv`](docs/lr_table.csv):

| Column | Meaning |
|--------|---------|
| `dataset` | value of `CORRUPTION.DATASET` (`cifar10_c`, `cifar100_c`, `imagenet_c`, `domainnet126`) |
| `backbone` | source model (`WideResNet-28-10`, `ResNeXt-29`, `ResNet-50`, `ViT-B/16`) |
| `optimizer` | value of `OPTIM.METHOD` (`Adam` or `SGD`) |
| `method` | adaptation method (`TENT`, `DeYO`, `CoME`, `BufferTTA`, `EATA-C`, `RDumb`) |
| `setting` | value of `SETTING` (`reset_each_shift`, `continual`, `gradual`, `correlated`, `mixed_domains`) |
| `lr` | value of `OPTIM.LR` shared by the Pure and P-DORM arms of the cell |

Pass the table's `lr` explicitly on the command line (`OPTIM.LR ...`): the learning rates stored in
the YAML files are only runnable defaults, not the per-cell frozen values above. Use the five seeds
`{1, 2, 3, 7, 14}` via `RNG_SEED`, and average the resulting `mean error` values.

Example — CIFAR-10-C, TENT, Adam, CTTA (from `docs/lr_table.csv`: `lr = 5e-4`):

```bash
# P-DORM arm
python test_time.py --cfg cfgs/cifar10_c/Ours_compare/tent_ours.yaml \
    MODEL.ADAPTATION tent_ours SETTING continual OPTIM.METHOD Adam OPTIM.LR 5e-4 \
    RNG_SEED 1 SAVE_DIR ../output

# Pure arm (same cell, same frozen LR)
python test_time.py --cfg cfgs/cifar10_c/tent.yaml \
    MODEL.ADAPTATION tent SETTING continual OPTIM.METHOD Adam OPTIM.LR 5e-4 \
    RNG_SEED 1 SAVE_DIR ../output
```

Other examples:

```bash
# SGD arm (CIFAR-10-C, TENT, SGD, CTTA => lr = 2e-3 from docs/lr_table.csv)
python test_time.py --cfg cfgs/cifar10_c/Ours_compare/tent_ours.yaml \
    MODEL.ADAPTATION tent_ours SETTING continual OPTIM.METHOD SGD \
    OPTIM.MOMENTUM 0.98 OPTIM.LR 2e-3 RNG_SEED 1 SAVE_DIR ../output

# PTTA on CIFAR-10-C: same cell as above but SETTING correlated + Dirichlet alpha 0.3 (lr = 1e-5)
python test_time.py --cfg cfgs/cifar10_c/Ours_compare/tent_ours.yaml \
    MODEL.ADAPTATION tent_ours SETTING correlated TEST.ALPHA_DIRICHLET 0.3 \
    OPTIM.METHOD Adam OPTIM.LR 1e-5 RNG_SEED 1 SAVE_DIR ../output

# ImageNet-C with ViT-B/16: reuse the imagenet_c configs and override MODEL.ARCH
python test_time.py --cfg cfgs/imagenet_c/Ours_compare/tent_ours.yaml \
    MODEL.ADAPTATION tent_ours MODEL.ARCH vit_base_patch16_224.augreg_in21k_ft_in1k \
    SETTING continual OPTIM.METHOD Adam OPTIM.LR 1e-4 RNG_SEED 1 SAVE_DIR ../output
```

Logs and the final `mean error` line are written under `SAVE_DIR` (default `../output`).

## P-DORM method entry points

Note on naming: the `ADATTA_*` config keys and the `AdaTTAOptimizer` / `AdaTTASGDOptimizer` class
names are the implementation names of P-DORM's internals (historical working name); the method is
presented as P-DORM throughout the paper.

Core implementation (self-contained, five files — one per optimizer family):

- `methods/Optimizer_AdaTTA/adat_adam.py`      — Adam variant
- `methods/Optimizer_AdaTTA/adat_sgd.py`       — SGD (momentum) variant
- `methods/Optimizer_AdaTTA/adat_rmsprop.py`   — RMSprop (momentum) variant
- `methods/Optimizer_AdaTTA/adat_adabelief.py` — AdaBelief variant
- `methods/Optimizer_AdaTTA/adat_lion.py`      — Lion variant

All five share the same per-layer sensor, anomaly score and trigger logic, and follow the standard
`torch.optim.Optimizer` interface, so any method can adopt P-DORM by swapping the optimizer
constructor. The vanilla (Pure) arm of the comparison uses `torch.optim` for Adam/SGD and the
bit-faithful single-tensor reproductions of RMSprop (with momentum), AdaBelief (0.2.0) and Lion in
`methods/Optimizer_AdaTTA/plain_optimizers.py`; each of these also exposes the same `rebuild_state`
operator that a P-DORM reset applies.

Integration layer (`*_ours.py`): each of the 6 files only (i) replaces the optimizer constructor in
`setup_optimizer()` — dispatching on `OPTIM.METHOD` to one of the five P-DORM variants — and (ii)
keeps its original adaptation loss; everything else is untouched relative to the vanilla method.

Reproducibility scope: the main results tables in the paper cover the Adam and SGD families; the
five-optimizer comparison (intro figure and appendix table) is produced with this same harness via
`OPTIM.METHOD`. The Boundary-Oracle variant of the detector analyzed in the appendix is not part
of this attachment.

Key hyperparameters (YACS group `OURS`, see `conf.py` for defaults):

| Key | Meaning |
|-----|---------|
| `ADATTA_K` | baseline reset-threshold coefficient $k_0$ ($T_{\mathrm{high}} = \mu + k_l \sigma$) |
| `ADATTA_W` / `ADATTA_W_MIN` | background window length / minimum fill (cold-start gate) |
| `ADATTA_C_LOW` | re-arm coefficient ($T_{\mathrm{low}} = \mu + c_{\mathrm{low}}\sigma$) |
| `ADATTA_BETA_STAT` | EMA decay of the sensor statistics $E[C]$, $\mathrm{Var}[C]$ |
| `ADATTA_TAU_V` | second-moment retention factor on reset (Adam/RMSprop/AdaBelief; 0.5, or 0.4 for Tent in the shipped configs; 1.0 = full keep) |
| `ADATTA_K_DYN` / `ADATTA_K_LAMBDA` | parameter-count-aware per-layer threshold (`small` = paper default; `fixed` = ablation with a single shared threshold) |
| `ADATTA_SENSOR_SOURCE` | `optimizer` (paper default: compare the current gradient with the optimizer's own pre-update direction) / `independent` dedicated EMA sensor (ablation) |
| `ADATTA_V612` | `True` (paper default): on a reset, clear the Z-window and background statistics ($\mu$, $\sigma$); the triggering score is not re-added; no armed/re-arm hysteresis. `False` = ablation variant that keeps the window and uses armed/re-arm hysteresis |
| `ADATTA_SGD_RESET_MODE` | SGD reset spectrum: `hard` (default) / `soft` / `credirect` / `cproj` |
| `ADATTA_ANOMALY_MODE` | sensor score: `z` = standardized anomaly score from the directional gradient-alignment criterion, upper tail (default) / `c` = raw cosine, lower tail (ablation) |
| `norm_thresh` | sensor cold-start threshold on its norm (optimizer constructor arg, not a yaml key) |

Minimal usage outside the harness:

```python
import torch.nn as nn
from methods.Optimizer_AdaTTA.adat_adam import AdaTTAOptimizer

model = build_your_model()  # any nn.Module
optimizer = AdaTTAOptimizer(
    model.parameters(), lr=2e-5,
    k=2.5, W=100, W_min=15, c_low=1.0, tau_v=0.5,
    k_dyn='small', v_6_1_2=True, sensor_source='optimizer')  # paper defaults
# The parameter-count-aware threshold (k_dyn != 'fixed') requires each
# parameter tensor's name. Inside the evaluation harness this is done once in
# methods/base.py; standalone users must do the same before the first step():
optimizer.set_param_names(model.parameters(),
                          [n for n, _ in model.named_parameters()])

# then use optimizer like any torch.optim.Optimizer:
#   loss.backward(); optimizer.step(); optimizer.zero_grad()
```

## Citation

If you find this code or the paper useful, please cite:

```bibtex
@inproceedings{pdorm2027,
  title     = {P-DORM: Parameter-Wise Dynamic Optimizer-State Reset for Test-Time Adaptation},
  author    = {Xu, Tianqi and others},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

This repository builds on a test-time adaptation evaluation harness and uses a vendored subset of
[RobustBench](https://github.com/RobustBench/robustbench). We thank the authors of TENT, DeYO,
EATA-C, CoME, BufferTTA, RDumb, and RobustBench for releasing their code and checkpoints.

## License

Released under the MIT License (see [LICENSE](LICENSE)). The `conf.py` header retains the
attribution of the upstream scaffolding it was built on.
