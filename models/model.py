import sys
import logging
import timm
import torch
import torch.nn as nn
import torchvision

from robustbench.model_zoo.architectures.utils_architectures import normalize_model, ImageNormalizer
from robustbench.model_zoo.enums import ThreatModel
from robustbench.utils import load_model

import os, gdown
from copy import deepcopy
from models import resnet26
# from datasets.imagenet_subsets import IMAGENET_A_MASK, IMAGENET_R_MASK, IMAGENET_D109_MASK

from packaging import version
from models import resnet_ttt


sys.path.append(f"{os.getcwd()}/datasets")
from imagenet_subsets import IMAGENET_A_MASK, IMAGENET_R_MASK, IMAGENET_D109_MASK

logger = logging.getLogger(__name__)


def get_torchvision_model(model_name, weight_version="IMAGENET1K_V1"):
    """
    Further details can be found here: https://pytorch.org/vision/0.14/models.html
    :param model_name: name of the model to create and initialize with pre-trained weights
    :param weight_version: name of the pre-trained weights to restore
    :return: pre-trained model
    """
    assert version.parse(torchvision.__version__) >= version.parse("0.13"), "Torchvision version has to be >= 0.13"
    # assert version.parse(torchvision.__version__) >= version.parse("0.11.1"), "Torchvision version has to be >= 0.11.1"

    # check if the specified model name is available in torchvision
    available_models = torchvision.models.list_models(module=torchvision.models)
    # available_models = torchvision.models.get_available_models()    
    if model_name not in available_models:
        raise ValueError(f"Model '{model_name}' is not available in torchvision. Choose from: {available_models}")

    # get the weight object of the specified model and the available weight initialization names
    model_weights = torchvision.models.get_model_weights(model_name)
    available_weights = [init_name for init_name in dir(model_weights) if "IMAGENET1K" in init_name]

    # check if the specified type of weights is available
    if weight_version not in available_weights:
        raise ValueError(f"Weight type '{weight_version}' is not supported for torchvision model '{model_name}'."
                         f" Choose from: {available_weights}")

    # restore the specified weights
    model_weights = getattr(model_weights, weight_version)

    # setup the specified model and initialize it with the specified pre-trained weights
    model = torchvision.models.get_model(model_name, weights=model_weights)

    # get the transformation and add the input normalization to the model
    transform = model_weights.transforms()
    model = normalize_model(model, transform.mean, transform.std)
    logger.info(f"Successfully restored '{weight_version}' pre-trained weights"
                f" for model '{model_name}' from torchvision!")
    return model


def get_timm_model(model_name, ckpt_dir=None):
    """
    Restore a pre-trained model from timm: https://github.com/huggingface/pytorch-image-models/tree/main/timm
    Quickstart: https://huggingface.co/docs/timm/quickstart
    :param model_name: name of the model to create and initialize with pre-trained weights
    :param ckpt_dir: optional local checkpoint dir; if `<ckpt_dir>/<model_name>.pth` exists,
        load from it directly (skips huggingface_hub download — required on servers with
        no internet access). Weights must match the timm pretrained cfg (e.g.
        vit_base_patch16_224.augreg_in21k_ft_in1k, md5 06ac73c84dee6a046be1237bb213a873).
    :return: pre-trained model
    """
    # check if the defined model name is supported as pre-trained model
    available_models = timm.list_models(pretrained=True)
    if model_name not in available_models:
        raise ValueError(f"Model '{model_name}' is not available in timm. Choose from: {available_models}")

    # local checkpoint takes precedence over huggingface_hub download.
    # NOTE: must load manually via torch.load + load_state_dict — passing
    # pretrained_cfg_overlay={"file": ...} makes timm treat the .pth as a TF-style
    # npz archive (np.load) and crash with KeyError on torch state_dicts.
    if ckpt_dir:
        local_ckpt = os.path.join(ckpt_dir, f"{model_name}.pth")
        if os.path.exists(local_ckpt):
            model = timm.create_model(model_name, pretrained=False)
            state_dict = torch.load(local_ckpt, map_location="cpu")
            if isinstance(state_dict, dict) and "state_dict" in state_dict \
                    and "model" in state_dict and hasattr(state_dict["state_dict"], "keys"):
                state_dict = state_dict["state_dict"]
            model.load_state_dict(state_dict)
            logger.info(f"Loaded '{model_name}' weights from local checkpoint: {local_ckpt}")
            # add the corresponding input normalization to the model — the HF path
            # below does the same; the local branch must stay behavior-identical
            # (09-14 audit: this branch previously returned UN-normalized inputs).
            # LEGACY ESCAPE (09-15): img ViT-B main-table runs keep the historical
            # UN-normalized [0,1] input convention (user decision: table frozen;
            # any img ViT-B run that must compare with existing main-table rows
            # sets TIMM_LOCAL_BRANCH_NO_NORM=1). DN126 is unaffected (ViTDomainNet126
            # normalizes inside its own wrapper, not via get_timm_model).
            if os.environ.get("TIMM_LOCAL_BRANCH_NO_NORM") == "1":
                logger.warning("TIMM_LOCAL_BRANCH_NO_NORM=1: SKIPPING input normalization "
                               "(legacy img main-table convention, [0,1] raw inputs)!")
            elif hasattr(model, "pretrained_cfg"):
                logger.info(f"Adding input normalization to the model using:"
                            f" mean={model.pretrained_cfg['mean']} \t std={model.pretrained_cfg['std']}")
                model = normalize_model(model, mean=model.pretrained_cfg["mean"], std=model.pretrained_cfg["std"])
            else:
                raise AttributeError(f"Attribute 'pretrained_cfg' is missing for model '{model_name}'"
                                     f" (local checkpoint branch). This prevents adding the correct"
                                     f" input normalization to the model!")
            return model
        logger.warning(f"Local checkpoint {local_ckpt} not found; falling back to huggingface_hub download.")

    # setup pre-trained model
    model = timm.create_model(model_name, pretrained=True)
    logger.info(f"Successfully restored the weights of '{model_name}' from timm.")

    # add the corresponding input normalization to the model
    if hasattr(model, "pretrained_cfg"):
        logger.info(f"General model information: {model.pretrained_cfg}")
        logger.info(f"Adding input normalization to the model using:"
                    f" mean={model.pretrained_cfg['mean']} \t std={model.pretrained_cfg['std']}")
        model = normalize_model(model, mean=model.pretrained_cfg["mean"], std=model.pretrained_cfg["std"])
    else:
        raise AttributeError(f"Attribute 'pretrained_cfg' is missing for model '{model_name}' from timm."
                             f" This prevents adding the correct input normalization to the model!")

    return model


class ResNetDomainNet126(torch.nn.Module):
    """
    Architecture used for DomainNet-126
    """
    def __init__(self, arch="resnet50", checkpoint_path=None, num_classes=126, bottleneck_dim=256):
        super().__init__()

        self.arch = arch
        self.bottleneck_dim = bottleneck_dim
        self.weight_norm_dim = 0

        # 1) ResNet backbone (up to penultimate layer)
        if not self.use_bottleneck:
            model = torchvision.models.get_model(self.arch, weights="IMAGENET1K_V1")
            modules = list(model.children())[:-1]
            self.encoder = torch.nn.Sequential(*modules)
            self._output_dim = model.fc.in_features
        # 2) ResNet backbone + bottlenck (last fc as bottleneck)
        else:
            model = torchvision.models.get_model(self.arch, weights="IMAGENET1K_V1")
            model.fc = torch.nn.Linear(model.fc.in_features, self.bottleneck_dim)
            bn = torch.nn.BatchNorm1d(self.bottleneck_dim)
            self.encoder = torch.nn.Sequential(model, bn)
            self._output_dim = self.bottleneck_dim

        self.fc = torch.nn.Linear(self.output_dim, num_classes)

        if self.use_weight_norm:
            self.fc = torch.nn.utils.weight_norm(self.fc, dim=self.weight_norm_dim)

        if checkpoint_path:
            self.load_from_checkpoint(checkpoint_path)
        else:
            logger.warning(f"No checkpoint path was specified. Continue with ImageNet pre-trained weights!")

        # add input normalization to the model
        self.encoder = nn.Sequential(ImageNormalizer((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), self.encoder)

    def forward(self, x, return_feats=False):
        # 1) encoder feature
        feat = self.encoder(x)
        feat = torch.flatten(feat, 1)

        logits = self.fc(feat)

        if return_feats:
            return feat, logits
        return logits

    def load_from_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = dict()
        model_state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint.keys() else checkpoint["model"]
        for name, param in model_state_dict.items():
            # get rid of 'module.' prefix brought by DDP
            name = name.replace("module.", "")
            state_dict[name] = param
        msg = self.load_state_dict(state_dict, strict=False)
        logging.info(
            f"Loaded from {checkpoint_path}; missing params: {msg.missing_keys}"
        )

    def get_params(self):
        """
        Backbone parameters use 1x lr; extra parameters use 10x lr.
        """
        backbone_params = []
        extra_params = []
        # case 1)
        if not self.use_bottleneck:
            backbone_params.extend(self.encoder.parameters())
        # case 2)
        else:
            resnet = self.encoder[1][0]
            for module in list(resnet.children())[:-1]:
                backbone_params.extend(module.parameters())
            # bottleneck fc + (bn) + classifier fc
            extra_params.extend(resnet.fc.parameters())
            extra_params.extend(self.encoder[1][1].parameters())
            extra_params.extend(self.fc.parameters())

        # exclude frozen params
        backbone_params = [param for param in backbone_params if param.requires_grad]
        extra_params = [param for param in extra_params if param.requires_grad]

        return backbone_params, extra_params

    @property
    def num_classes(self):
        return self.fc.weight.shape[0]

    @property
    def output_dim(self):
        return self._output_dim

    @property
    def use_bottleneck(self):
        return self.bottleneck_dim > 0

    @property
    def use_weight_norm(self):
        return self.weight_norm_dim >= 0


class ViTDomainNet126(torch.nn.Module):
    """
    ViT-B/16 wrapper for DomainNet-126 (mirror of ResNetDomainNet126 interface:
    .encoder / .fc attributes for split_up_model, forward(x, return_feats),
    load_from_checkpoint with 'module.' stripping + missing-params log line).

    Dual entry (9.14 plan r3 §3.1 — train and eval instantiate the SAME class,
    no separate train-side structure allowed):
      - train entry: imagenet_init_path=timm augreg ckpt -> keep the 1000-class
        head, load strict=True, then reset_classifier(0) (head becomes Identity)
      - eval entry: checkpoint_path=self-trained 126-class ckpt; body created
        headless (num_classes=0 -> Identity) — state_dict keys align exactly
        with what the train entry saves (encoder.1.* / fc.*).

    Input normalization lives inside the wrapper (ImageNormalizer first), so the
    [0,1] tensors from the dataloader are normalized here — NOT via get_timm_model.
    """
    def __init__(self, arch="vit_base_patch16_224.augreg_in21k_ft_in1k",
                 checkpoint_path=None, num_classes=126, imagenet_init_path=None):
        super().__init__()

        self.arch = arch

        if imagenet_init_path:
            # train entry: keep the timm 1000-class head so the IN-21K->1K ckpt
            # loads strict=True (closed-loop key check), then drop the head.
            body = timm.create_model(arch, pretrained=False)
            body.load_state_dict(torch.load(imagenet_init_path, map_location="cpu"), strict=True)
            body.reset_classifier(0)
        else:
            # eval entry: timm body WITHOUT classifier head -> pooled 768-d features
            body = timm.create_model(arch, pretrained=False, num_classes=0)
        cfgp = body.pretrained_cfg
        # NOTE: augreg family mean/std = (0.5, 0.5, 0.5) — NOT res50's
        # (0.485,...)/(0.229,...); always read from pretrained_cfg, never hardcode.
        self.encoder = nn.Sequential(ImageNormalizer(cfgp["mean"], cfgp["std"]), body)
        self._output_dim = body.num_features
        self.fc = nn.Linear(self._output_dim, num_classes)

        if checkpoint_path:
            self.load_from_checkpoint(checkpoint_path)  # logs "missing params: []"
        elif imagenet_init_path is None:
            # no silent fallback: both entries missing = random init — a silently
            # wrong (random) batch of logs is worse than a crash (9.14 r3 §3.1).
            raise ValueError(
                f"ViTDomainNet126 requires checkpoint_path (eval) or imagenet_init_path (train); "
                f"got checkpoint_path={checkpoint_path!r}, imagenet_init_path={imagenet_init_path!r}."
            )

    def forward(self, x, return_feats=False):
        feat = self.encoder(x)                     # [B, 768] (timm global pool)
        logits = self.fc(feat)
        if return_feats:
            return feat, logits
        return logits

    def load_from_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"DomainNet-126 ViT-B source ckpt not found: {checkpoint_path}. "
                f"Train it first: bash experiments/DomainNet126/run_train_dn_vitb.sh "
                f"(9.14 plan Phase 0)."
            )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = dict()
        model_state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint.keys() else checkpoint["model"]
        for name, param in model_state_dict.items():
            # get rid of 'module.' prefix brought by DDP
            name = name.replace("module.", "")
            state_dict[name] = param
        msg = self.load_state_dict(state_dict, strict=False)
        assert not msg.missing_keys and not msg.unexpected_keys, \
            f"ckpt load failed for {checkpoint_path}: missing={msg.missing_keys} unexpected={msg.unexpected_keys}"
        logging.info(
            f"Loaded from {checkpoint_path}; missing params: {msg.missing_keys}"
        )

    @property
    def num_classes(self):
        return self.fc.weight.shape[0]

    @property
    def output_dim(self):
        return self._output_dim


class BaseModel(torch.nn.Module):
    """
    Change the model structure to perform the adaptation "AdaContrast" for other datasets
    """
    def __init__(self, model, arch_name, dataset_name):
        super().__init__()

        self.encoder, self.fc = split_up_model(model, arch_name=arch_name, dataset_name=dataset_name)
        if isinstance(self.fc, nn.Sequential):
            for module in self.fc.modules():
                if isinstance(module, nn.Linear):
                    self._num_classes = module.out_features
                    self._output_dim = module.in_features
        elif isinstance(self.fc, nn.Linear):
            self._num_classes = self.fc.out_features
            self._output_dim = self.fc.in_features
        else:
            raise ValueError("Unable to detect output dimensions")

    def forward(self, x, return_feats=False):
        # 1) encoder feature
        feat = self.encoder(x)
        feat = torch.flatten(feat, 1)

        logits = self.fc(feat)

        if return_feats:
            return feat, logits
        return logits

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def output_dim(self):
        return self._output_dim


class ImageNetXMaskingLayer(torch.nn.Module):
    """ Following: https://github.com/hendrycks/imagenet-r/blob/master/eval.py
    """
    def __init__(self, mask):
        super().__init__()
        self.mask = mask

    def forward(self, x):
        return x[:, self.mask]


class ImageNetXWrapper(torch.nn.Module):
    def __init__(self, model, mask):
        super().__init__()
        self.__dict__ = model.__dict__.copy()

        self.masking_layer = ImageNetXMaskingLayer(mask)

    def forward(self, x):
        logits = self.model(self.normalize(x))
        return self.masking_layer(logits)


class TransformerWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.__dict__ = model.__dict__.copy()

    def forward(self, x):
        # Reshape and permute the input tensor
        x = self.normalize(x)
        x = self.model._process_input(x)
        n = x.shape[0]

        # Expand the class token to the full batch
        batch_class_token = self.model.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)

        x = self.model.encoder(x)

        # Classifier "token" as used by standard language architectures
        x = x[:, 0]
        return x


def get_model(cfg, num_classes, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    if cfg.CORRUPTION.DATASET == "domainnet126":
        if str(cfg.MODEL.ARCH).startswith("vit"):
            # ViT-B for DomainNet-126 (self-trained Real source ckpt, see
            # ViT-B for DomainNet-126 (self-trained Real source checkpoint)
            base_model = ViTDomainNet126(arch=cfg.MODEL.ARCH, checkpoint_path=cfg.CKPT_PATH, num_classes=num_classes)
        else:
            # original ResNet-50 path — unchanged (byte-identical dispatch for all
            # existing res50 DN126 runs)
            base_model = ResNetDomainNet126(arch=cfg.MODEL.ARCH, checkpoint_path=cfg.CKPT_PATH, num_classes=num_classes)
    else:
        try:
            # load model from torchvision
            base_model = get_torchvision_model(cfg.MODEL.ARCH, weight_version=cfg.MODEL.WEIGHTS)
        except ValueError:
            try:
                # load model from timm (local ckpt if available, else huggingface_hub)
                base_model = get_timm_model(cfg.MODEL.ARCH, ckpt_dir=cfg.CKPT_DIR)
            except ValueError:
                try:
                    # load some custom models
                    if cfg.MODEL.ARCH == "resnet26_gn":
                        base_model = resnet26.build_resnet26()
                        checkpoint = torch.load(cfg.CKPT_PATH, map_location="cpu")
                        base_model.load_state_dict(checkpoint['net'])
                        base_model = normalize_model(base_model, resnet26.MEAN, resnet26.STD)
                    
                    elif cfg.MODEL.ARCH == "resnet50_ttt":
                        """ Following: https://github.com/vita-epfl/ttt-plus-plus"""
                        if "cifar10_c" in cfg.CORRUPTION.DATASET:
                            ckpt_path = os.path.join(cfg.CKPT_DIR, "cifar10/ckpt.pth")
                            if not os.path.exists(ckpt_path):
                                ckpt_url = "https://drive.google.com/uc?id=1TWiFJY_q5uKvNr9x3Z4CiK2w9Giqk9Dx"
                                print(f"Checkpoint file does not exist. Downloading from {ckpt_url}...")
                                os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                                gdown.download(ckpt_url, output=ckpt_path, quiet=False)
                                
                            ckpt = torch.load(ckpt_path)
                            state_dict = ckpt["model"]
                            net_dict = {}
                            classifier = resnet_ttt.LinearClassifier(num_classes=10).to(device)
                            ext = resnet_ttt.SupConResNet().to(device).encoder
                            net = resnet_ttt.ExtractorHead(ext, classifier).to(device)
                            for k, v in state_dict.items():
                                if k[:4] == "head":
                                    continue
                                else:
                                    k = k.replace("encoder.", "ext.")
                                    k = k.replace("fc.", "head.fc.")
                                    net_dict[k] = v

                            net.load_state_dict(net_dict)
                            base_model = net

                        elif "cifar100_c" in cfg.CORRUPTION.DATASET:
                            ckpt_path = os.path.join(cfg.CKPT_DIR, "cifar100/ckpt.pth")
                            if not os.path.exists(ckpt_path):
                                ckpt_url = "https://drive.google.com/uc?id=1-8KNUXXVzJIPvao-GxMp2DiArYU9NBRs"
                                print(f"Checkpoint file does not exist. Downloading from {ckpt_url}...")
                                os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                                gdown.download(ckpt_url, output=ckpt_path, quiet=False)
                                
                            ckpt = torch.load(ckpt_path)
                            state_dict = ckpt["model"]
                            net_dict = {}
                            classifier = resnet_ttt.LinearClassifier(num_classes=100).to(device)
                            ext = resnet_ttt.SupConResNet().to(device).encoder
                            net = resnet_ttt.ExtractorHead(ext, classifier).to(device)
                            for k, v in state_dict.items():
                                if k[:4] == "head":
                                    continue
                                else:
                                    k = k.replace("encoder.", "ext.")
                                    k = k.replace("fc.", "head.fc.")
                                    net_dict[k] = v

                            net.load_state_dict(net_dict)
                            base_model = net

                    else:
                        raise ValueError(f"Model {cfg.MODEL.ARCH} is not supported!")
                    logger.info(f"Successfully restored model '{cfg.MODEL.ARCH}' from: {cfg.CKPT_PATH}")
                except ValueError:
                    # load model from robustbench
                    dataset_name = cfg.CORRUPTION.DATASET.split("_")[0]
                    base_model = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, dataset_name, ThreatModel.corruptions)

        if cfg.CORRUPTION.DATASET == "imagenet_a":
            base_model = ImageNetXWrapper(base_model, IMAGENET_A_MASK)
        elif cfg.CORRUPTION.DATASET == "imagenet_r":
            base_model = ImageNetXWrapper(base_model, IMAGENET_R_MASK)
        elif cfg.CORRUPTION.DATASET == "imagenet_d109":
            base_model = ImageNetXWrapper(base_model, IMAGENET_D109_MASK)

    return base_model.to(device)

def split_up_model(model, arch_name, dataset_name):
    """
    Split up the model into an encoder and a classifier.
    This is required for methods like RMT and AdaContrast
    :param model: model to be split up
    :param arch_name: name of the network
    :param dataset_name: name of the dataset
    :return: encoder and classifier
    """
    if hasattr(model, "model") and hasattr(model.model, "pretrained_cfg") and hasattr(model.model, model.model.pretrained_cfg["classifier"]):
        # split up models loaded from timm
        classifier = deepcopy(getattr(model.model, model.model.pretrained_cfg["classifier"]))
        encoder = model
        encoder.model.reset_classifier(0)
        if isinstance(model, ImageNetXWrapper):
            encoder = nn.Sequential(encoder.normalize, encoder.model)

    elif arch_name == "Standard" and dataset_name in {"cifar10", "cifar10_c"}:
        encoder = nn.Sequential(*list(model.children())[:-1], nn.AvgPool2d(kernel_size=8, stride=8), nn.Flatten())
        classifier = model.fc
    elif arch_name == "Hendrycks2020AugMix_WRN":
        normalization = ImageNormalizer(mean=model.mu, std=model.sigma)
        encoder = nn.Sequential(normalization, *list(model.children())[:-1], nn.AvgPool2d(kernel_size=8, stride=8), nn.Flatten())
        classifier = model.fc
    elif arch_name == "Hendrycks2020AugMix_ResNeXt":
        normalization = ImageNormalizer(mean=model.mu, std=model.sigma)
        encoder = nn.Sequential(normalization, *list(model.children())[:2], nn.ReLU(), *list(model.children())[2:-1], nn.Flatten())
        classifier = model.classifier
    elif dataset_name == "domainnet126":
        encoder = model.encoder
        classifier = model.fc
    elif "resnet" in arch_name or "resnext" in arch_name or "wide_resnet" in arch_name or arch_name in {"Standard_R50", "Hendrycks2020AugMix", "Hendrycks2020Many", "Geirhos2018_SIN"}:
        if "ttt" in arch_name:
            encoder = nn.Sequential(*list(model.children())[:-1], nn.Flatten())
            classifier = model.head.fc
        else:
            encoder = nn.Sequential(model.normalize, *list(model.model.children())[:-1], nn.Flatten())
            classifier = model.model.fc
    elif "densenet" in arch_name:
        encoder = nn.Sequential(model.normalize, model.model.features, nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
        classifier = model.model.classifier
    elif "efficientnet" in arch_name:
        encoder = nn.Sequential(model.normalize, model.model.features, model.model.avgpool, nn.Flatten())
        classifier = model.model.classifier
    elif "mnasnet" in arch_name:
        encoder = nn.Sequential(model.normalize, model.model.layers, nn.AdaptiveAvgPool2d(output_size=(1, 1)), nn.Flatten())
        classifier = model.model.classifier
    elif "shufflenet" in arch_name:
        encoder = nn.Sequential(model.normalize, *list(model.model.children())[:-1], nn.AdaptiveAvgPool2d(output_size=(1, 1)), nn.Flatten())
        classifier = model.model.fc
    elif "vit_" in arch_name and not "maxvit_" in arch_name:
        encoder = TransformerWrapper(model)
        classifier = model.model.heads.head
    elif "swin_" in arch_name:
        encoder = nn.Sequential(model.normalize, model.model.features, model.model.norm, model.model.permute, model.model.avgpool, model.model.flatten)
        classifier = model.model.head
    elif "convnext" in arch_name:
        encoder = nn.Sequential(model.normalize, model.model.features, model.model.avgpool)
        classifier = model.model.classifier
    elif arch_name == "mobilenet_v2":
        encoder = nn.Sequential(model.normalize, model.model.features, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
        classifier = model.model.classifier
    else:
        raise ValueError(f"The model architecture '{arch_name}' is not supported for dataset '{dataset_name}'.")

    # add a masking layer to the classifier
    if dataset_name == "imagenet_a":
        classifier = nn.Sequential(classifier, ImageNetXMaskingLayer(IMAGENET_A_MASK))
    elif dataset_name == "imagenet_r":
        classifier = nn.Sequential(classifier, ImageNetXMaskingLayer(IMAGENET_R_MASK))
    elif dataset_name == "imagenet_d109":
        classifier = nn.Sequential(classifier, ImageNetXMaskingLayer(IMAGENET_D109_MASK))

    return encoder, classifier
