# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration file (powered by YACS)."""

import argparse
import os
import sys
import logging
import random
import torch
import numpy as np
from datetime import datetime
from iopath.common.file_io import g_pathmgr
from yacs.config import CfgNode as CfgNode

# Global config object (example usage: from core.config import cfg)
_C = CfgNode()
cfg = _C

# ---------------------------------- Misc options --------------------------- #
# Config device
_C.DEVICE = "cuda"

# Setting - see README.md for more information
_C.SETTING = "continual"

# Data directory
_C.DATA_DIR = "../data"

# Weight directory
_C.CKPT_DIR = "../ckpt"

# Output directory
_C.SAVE_DIR = "../output"

# Path to a specific checkpoint
_C.CKPT_PATH = ""

# Log destination (in SAVE_DIR)
_C.LOG_DEST = "log.txt"

# Log datetime
_C.LOG_TIME = ''

# Seed to use. If None, seed is not set!
# Note that non-determinism is still present due to non-deterministic GPU ops.
_C.RNG_SEED = 1

# Deterministic experiments.
_C.DETERMINISM = False

# Optional description of a config

# ----------------------------- Model options ------------------------------- #
_C.MODEL = CfgNode()

# Some of the available models can be found here:
# Torchvision: https://pytorch.org/vision/0.14/models.html
# timm: https://github.com/huggingface/pytorch-image-models/tree/v0.6.13
# RobustBench: https://github.com/RobustBench/robustbench

_C.MODEL.ARCH = 'Standard'

# Type of pre-trained weights for torchvision models. See: https://pytorch.org/vision/0.14/models.html
_C.MODEL.WEIGHTS = "IMAGENET1K_V1"

# Inspect the cfgs directory to see all possibilities
_C.MODEL.ADAPTATION = 'source'

# Reset the model before every new batch
_C.MODEL.EPISODIC = False

# ----------------------------- Corruption options -------------------------- #
_C.CORRUPTION = CfgNode()

# Dataset for evaluation
_C.CORRUPTION.DATASET = 'cifar10_c'

# Check https://github.com/hendrycks/robustness for corruption details
_C.CORRUPTION.TYPE = ['gaussian_noise', 'shot_noise', 'impulse_noise',
                      'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
                      'snow', 'frost', 'fog', 'brightness', 'contrast',
                      'elastic_transform', 'pixelate', 'jpeg_compression']
_C.CORRUPTION.SEVERITY = [5]

# Number of examples to evaluate. If num_ex is changed, each sequence is subsampled to the specified amount
# For ImageNet-C, RobustBench loads a list containing 5000 samples.
_C.CORRUPTION.NUM_EX = -1

# ------------------------------- Batch norm options ------------------------ #
_C.OPTIM = CfgNode()

# Number of updates per batch
_C.OPTIM.STEPS = 1

# Learning rate
_C.OPTIM.LR = 1e-3

# Choices: Adam, SGD, RMSprop, AdaBelief, Lion
_C.OPTIM.METHOD = 'Adam'
# _C.OPTIM.METHOD = 'SGD'

# Beta
_C.OPTIM.BETA = 0.9

# Momentum
_C.OPTIM.MOMENTUM = 0.9

# Momentum dampening
_C.OPTIM.DAMPENING = 0.0

# Nesterov momentum
_C.OPTIM.NESTEROV = True

# L2 regularization
_C.OPTIM.WD = 0.0

# ------- P-DORM: prediction-guided dynamic online reset of moments -------- #
_C.OURS = CfgNode()
_C.OURS.ADATTA_BETA_STAT = 0.9    # sensor EMA statistical decay
_C.OURS.ADATTA_TAU_V = 0.5        # second-moment retention on reset (Adam only: v <- tau_v * v)
_C.OURS.ADATTA_K = 2.5            # trigger threshold coefficient (T_high = mu + k*sigma)
_C.OURS.ADATTA_W = 100            # background window length (per layer)
_C.OURS.ADATTA_W_MIN = 15         # minimum window fill before triggering (cold-start gate)
_C.OURS.ADATTA_C_LOW = 1.0        # re-arm coefficient (T_low = mu + c_low*sigma)
_C.OURS.ADATTA_V612 = True        # P-DORM default (paper): on a reset, clear the Z-window and
#                                 re-initialize the running statistics (no armed/re-arm hysteresis).
#                                 Set False for the ablation variant that keeps the hysteresis.
# Parameter-count-aware per-layer threshold:
#   k_l = clip(2.5 + lambda*s(w_l) + b, 2, 3), w_l = module-level rank-ECDF(numel),
#   mean_l k_l = 2.5; s(w): small=2w-1 / large=1-2w / mid=6(w-1/2)^2-1/2 / ends=1/2-6(w-1/2)^2
_C.OURS.ADATTA_K_DYN = 'small'   # parameter-aware threshold allocation (paper default):
#                                 'small' | 'fixed' | 'large' | 'mid' | 'ends'
_C.OURS.ADATTA_K_LAMBDA = 0.5     # modulation amplitude (requires 0 <= lambda <= 0.5)
_C.OURS.ADATTA_SENSOR_SOURCE = 'optimizer'  # detection signal (paper default: 'optimizer' = compare
#                                 the current gradient with the optimizer's own pre-update direction);
#                                 'independent' = dedicated EMA sensor (ablation)
_C.OURS.ADATTA_ANOMALY_MODE = 'z'  # 'z' (standardized surprise score, upper tail) | 'c' (raw cosine, lower tail)
# SGD reset spectrum R applied to the momentum buffer before the standard update
# (default 'hard' = production behavior)
_C.OURS.ADATTA_SGD_RESET_MODE = 'hard'   # 'hard' (m <- 0) | 'soft' (m <- alpha*m) | 'credirect' | 'cproj'
_C.OURS.ADATTA_SGD_RESET_ALPHA = 0.25    # soft contraction coefficient (soft only)
_C.OURS.ADATTA_SGD_RESET_CAP_K = 1.0     # magnitude cap coefficient (credirect only)

# --------------------------------- BufferTTA options ------------------------------- #
_C.BUFFER = CfgNode()
_C.BUFFER.WITH_BN = False          # also train BN parameters
_C.BUFFER.ALPHA_INIT = 1e-5        # BufferLayer alpha parameter init value

# --------------------------------- AdaDEM options ------------------------- #
_C.DEYO = CfgNode()
_C.DEYO.MARGIN_ENT = 0.5            # Entropy filtering threshold (deyo_margin)
_C.DEYO.AUG_TYPE = "patch"          # Perturbation type: "occ", "patch", "pixel"
_C.DEYO.OCCLUSION_SIZE = 16         # Occlusion window size (for "occ" aug)
_C.DEYO.ROW_START = 8               # Occlusion row start (for "occ" aug)
_C.DEYO.COLUMN_START = 8            # Occlusion column start (for "occ" aug)
_C.DEYO.PATCH_LEN = 8               # Patch shuffle size (for "patch" aug)
_C.DEYO.FILTER_PLPD = True          # Whether to filter by PLPD threshold
_C.DEYO.PLPD_THRESHOLD = 0.1        # PLPD threshold for sample selection
_C.DEYO.REWEIGHT_ENT = 0.0          # Entropy reweighting coefficient
_C.DEYO.REWEIGHT_PLPD = 0.0         # PLPD reweighting coefficient
_C.DEYO.MARGIN = 0.5                # Reweighting margin

# --------------------------------- EATA-C options ------------------------- #
_C.EATA_C = CfgNode()
_C.EATA_C.MARGIN_E0 = 0.4           # Entropy filtering threshold (eata_margin_e0)
_C.EATA_C.MARGIN_D0 = 0.5           # Cosine similarity redundancy threshold (eata_margin_d0)
_C.EATA_C.STOCHASTIC_DEPTH_RATIO = 0.2  # Dropout ratio for sub-network
_C.EATA_C.CONSISTENCY_SMOOTH_P = 0.5    # Smoothing factor for consistency
_C.EATA_C.ENTROPY_ALPHA = 1.0       # Entropy loss weight

# --------------------------------- RDumb options -------------------------- #
_C.RDUMB = CfgNode()

# Reset the whole model to the source weights every T update steps (paper: T=1000).
# Note: the paper uses batch=64 (64,000 samples per period); with batch=200 the
# equivalent sample pace is about T=320 (cfgs/*/rdumb.yaml uses this value so the
# reset actually triggers within the stream). T=1000 almost never triggers on a
# ~150K-sample stream (~750 steps).
_C.RDUMB.RESET_EVERY = 1000

# Entropy reliability filter: H0 = H0_FACTOR * ln(C) (paper: H0 = 0.4 * ln(C))
_C.RDUMB.H0_FACTOR = 0.4

# Redundancy filter threshold eps: keep samples with |cos(p_i, p_bar)| < eps (paper: 0.05).
# Note: with C=10 the probability-vector cosine has a lower bound (for a uniform
# p_bar, cos >= 1/sqrt(C) ~= 0.316 > 0.05), so the literal 0.05 would flag almost
# every sample as redundant. The reference reimplementation (cfgs/*/rdumb.yaml)
# uses 0.4 and our EATA-C uses 0.5. The default keeps the literal paper value;
# use cfgs/*/rdumb.yaml (0.4) for actual runs.
_C.RDUMB.MARGIN_D0 = 0.05

# Prediction-probability EMA momentum: p_bar <- m*p_bar + (1-m)*mean(p) (same convention as EATA-C)
_C.RDUMB.EMA_MOMENTUM = 0.9

_C.TEST = CfgNode()

# Number of workers for test data loading
_C.TEST.NUM_WORKERS = 4

# Batch size for evaluation (and updates for norm + tent)
_C.TEST.BATCH_SIZE = 128

# If the batch size is 1, a sliding window approach can be applied by setting window length > 1
_C.TEST.WINDOW_LENGTH = 1

# Number of augmentations for methods relying on TTA (test time augmentation)
_C.TEST.N_AUGMENTATIONS = 32

# The alpha value of the dirichlet distribution used for sorting the class labels.
_C.TEST.ALPHA_DIRICHLET = 0.0

# --------------------------------- CUDNN options --------------------------- #
_C.CUDNN = CfgNode()

# Benchmark to select fastest CUDNN algorithms (best for fixed input sizes)
_C.CUDNN.BENCHMARK = True

# --------------------------------- Default config -------------------------- #
_CFG_DEFAULT = _C.clone()
_CFG_DEFAULT.freeze()


def merge_from_file(cfg_file):
    print(f"Loading config from {cfg_file}")
    with g_pathmgr.open(cfg_file, "r") as f:
        cfg = _C.load_cfg(f)
    _C.merge_from_other_cfg(cfg)


def load_cfg_from_args(description="Config options."):
    """Load config from command line args and set any specified options."""
    current_time = datetime.now().strftime("%y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cfg", dest="cfg_file", type=str, required=False,
                        help="Config file location")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER,
                        help="See conf.py for all options")
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    args = parser.parse_args()

    merge_from_file(args.cfg_file)
    cfg.merge_from_list(args.opts)

    log_dest = os.path.basename(args.cfg_file)
    log_dest = log_dest.replace('.yaml', '_{}.txt'.format(current_time))

    cfg.SAVE_DIR = os.path.join(cfg.SAVE_DIR, f"{cfg.MODEL.ADAPTATION}_{cfg.CORRUPTION.DATASET}_{current_time}")
    g_pathmgr.mkdirs(cfg.SAVE_DIR)
    cfg.LOG_TIME, cfg.LOG_DEST = current_time, log_dest
    cfg.freeze()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(filename)s: %(lineno)4d]: %(message)s",
        datefmt="%y/%m/%d %H:%M:%S",
        handlers=[
            logging.FileHandler(os.path.join(cfg.SAVE_DIR, cfg.LOG_DEST)),
            logging.StreamHandler()
        ])

    if cfg.RNG_SEED:
        torch.manual_seed(cfg.RNG_SEED)
        torch.cuda.manual_seed(cfg.RNG_SEED)
        np.random.seed(cfg.RNG_SEED)
        random.seed(cfg.RNG_SEED)
        torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK

        if cfg.DETERMINISM:
            # enforce determinism
            if hasattr(torch, "set_deterministic"):
                torch.set_deterministic(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

    logger = logging.getLogger(__name__)
    version = [torch.__version__, torch.version.cuda,
               torch.backends.cudnn.version()]
    logger.info("PyTorch Version: torch={}, cuda={}, cudnn={}".format(*version))
    logger.info(cfg)


def complete_data_dir_path(root, dataset_name):
    # map dataset name to data directory name
    mapping = {"imagenet": "imagenet2012",
               "imagenet_c": "ImageNet-C",
               "imagenet_r": "imagenet-r",
               "imagenet_k": os.path.join("ImageNet-Sketch", "sketch"),
               "imagenet_a": "imagenet-a",
               "imagenet_d": "imagenet-d",      # do not change
               "imagenet_d109": "imagenet-d",   # do not change
               "domainnet126": "DomainNet-126", # directory containing the 6 splits of "cleaned versions" from http://ai.bu.edu/M3SDA/#dataset
               "office31": "office-31",
               "visda": "visda-2017",
               "cifar10": "",  # do not change the following values
               "cifar10_c": "",
               "cifar100": "",
               "cifar100_c": "",
               }
    return os.path.join(root, mapping[dataset_name])


def get_num_classes(dataset_name):
    dataset_name2num_classes = {"cifar10": 10, "cifar10_c": 10, "cifar100": 100,  "cifar100_c": 100,
                                "imagenet": 1000, "imagenet_c": 1000, "imagenet_k": 1000, "imagenet_r": 200,
                                "imagenet_a": 200, "imagenet_d": 164, "imagenet_d109": 109, "imagenet200": 200,
                                "domainnet126": 126, "office31": 31, "visda": 12
                                }
    return dataset_name2num_classes[dataset_name]


def get_domain_sequence(ckpt_path):
    assert ckpt_path.endswith('.pth') or ckpt_path.endswith('.pt') or ckpt_path.endswith('.tar')
    domain = cfg.CKPT_PATH.replace('.pth', '').split(os.sep)[-1].split('_')[1]
    mapping = {"real": ["clipart", "painting", "sketch"],
               "clipart": ["sketch", "real", "painting"],
               "painting": ["real", "sketch", "clipart"],
               "sketch": ["painting", "clipart", "real"],
               }
    return mapping[domain]

def adaptation_method_lookup(adaptation):
    lookup_table = {
                    "tent": "Tent",
                    "tent_ours": "Tent_OURS",
                    "deyo": "DEYO",
                    "deyo_ours": "DEYO_OURS",
                    "rdumb": "RDumb",
                    "rdumb_ours": "RDumb_OURS",
                    "come": "COME",
                    "come_ours": "COME_OURS",
                    "buffer_tta": "BufferTTA",
                    "buffer_tta_ours": "BufferTTA_OURS",
                    "eata_c": "EATA_C",
                    "eata_c_ours": "EATA_C_OURS",
    }
    assert adaptation in lookup_table.keys(), \
        f"Adaptation method '{adaptation}' is not supported! Choose from: {list(lookup_table.keys())}"
    return lookup_table[adaptation]
