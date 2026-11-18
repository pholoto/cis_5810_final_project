"""Official-release adapters and explicit training capabilities for extra detectors."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from .config import CACHE, UP, EXTRA_MODEL_NAMES
from .detectors import module, package

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
EXTRA_MODELS = EXTRA_MODEL_NAMES + ['npr_no_crop']
TRAINING_LIMITS = {
    'drct': 'DRCT requires diffusion-reconstructed real/fake training data. Supply --reconstructions with a verified reconstruction manifest; ordinary binary BCE is not its training procedure.',
}


def checkpoint_path(name):
    if name.startswith('npr'):
        return CACHE / 'detectors/npr' / ('NPR.pth' if name in ('npr', 'npr_no_crop') else 'model_epoch_last_3090.pth')
    if name.startswith('effort_'):
        return CACHE / f'detectors/effort/{name.removeprefix("effort_")}.pth'
    if name in ('spai', 'fatformer'):
        return CACHE / f'detectors/{name}/{name}.pth'
    if name.startswith('drct_'):
        _, backbone, domain = name.split('_')
        group = 'GenImage' if domain == 'genimage' else 'DRCT-2M'
        domain = 'sdv14' if domain == 'genimage' else domain
        pattern = 'convnext_base' if backbone == 'convnext' else 'clip-ViT-L-14'
        candidates = sorted(p for p in (CACHE / 'detectors/drct').rglob('*.pth')
                            if group in p.parts and domain in p.parts and pattern in str(p))
        if len(candidates) != 1:
            raise FileNotFoundError(f'{name}: extract the official DRCT archive first; expected one checkpoint, found {len(candidates)}')
        return candidates[0]
    raise ValueError(name)


def training_blocker(name, reconstructions=None):
    if name == 'npr_no_crop':
        return 'npr_no_crop is an inference-only preprocessing variant; fine-tune npr instead.'
    if name.startswith('drct_') and reconstructions is None:
        return TRAINING_LIMITS['drct']
    return None


def available_extras(finetune=False, reconstructions=None):
    selected, excluded = [], {}
    for name in EXTRA_MODEL_NAMES:
        reason = training_blocker(name, reconstructions) if finetune else None
        try:
            if not checkpoint_path(name).is_file():
                reason = 'Released checkpoint not available locally'
        except FileNotFoundError as exc:
            reason = str(exc)
        if reason:
            excluded[name] = reason
        else:
            selected.append(name)
    return selected, excluded


def definitions(path, names, namespace=None):
    """Import official definitions without importing their CLI/benchmark registries."""
    source = ast.parse(path.read_text())
    selected = [node for node in source.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError(f'Upstream definitions changed: {path}')
    scope = dict(torch=torch, nn=nn, F=F, math=math)
    scope.update(namespace or {})
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    return SimpleNamespace(**scope)


def load_state(path):
    # Only allow the concrete configuration container shipped by the authors.
    from yacs.config import CfgNode
    import argparse
    with torch.serialization.safe_globals([CfgNode, argparse.Namespace]):
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def build_npr(name):
    upstream = module('npr_official_resnet', UP / 'npr/networks/resnet.py')
    model = upstream.resnet50(pretrained=False, num_classes=1)
    saved = load_state(checkpoint_path(name))
    state = {k.removeprefix("module."): v for k, v in saved.get("model", saved).items()}
    model.load_state_dict(state, strict=True)
    transform = T.Compose([T.Resize((256, 256)), *([] if name == 'npr_no_crop' else [T.CenterCrop(224)]), T.ToTensor(),
                           T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return model, transform, True, 'Resize 256x256, optional center crop 224, ImageNet normalization; NPR inside model'


def build_effort(name):
    from transformers import CLIPVisionConfig, CLIPVisionModel
    official = definitions(UP / 'effort/DeepfakeBench/training/detectors/effort_detector.py', ['SVDResidualLinear'])
    saved = load_state(checkpoint_path(name))
    state = saved.get('state_dict', saved.get('model', saved))
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    class Effort(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = CLIPVisionModel(CLIPVisionConfig(hidden_size=1024, intermediate_size=4096,
                num_hidden_layers=24, num_attention_heads=16, patch_size=14, image_size=224,
                hidden_act='quick_gelu')).vision_model
            self.head = nn.Linear(1024, 2)
            for key in [k.removesuffix('.weight_main') for k in state if k.endswith('.weight_main')]:
                original = self.get_submodule(key)
                replacement = official.SVDResidualLinear(original.in_features, original.out_features,
                                                         r=1023, bias=original.bias is not None)
                for suffix in ('S_residual', 'U_residual', 'V_residual', 'S_r', 'U_r', 'V_r'):
                    if key + '.' + suffix in state:
                        setattr(replacement, suffix, nn.Parameter(torch.empty_like(state[key + '.' + suffix])))
                parent, attr = key.rsplit('.', 1)
                setattr(self.get_submodule(parent), attr, replacement)
        def forward(self, x):
            return self.head(self.backbone(x).pooler_output)
    model = Effort()
    model.load_state_dict(state, strict=True)
    import cv2
    import numpy as np
    normalize = T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
    def transform(image):
        return normalize(cv2.resize(np.asarray(image), (224, 224), interpolation=cv2.INTER_CUBIC))
    return model, transform, False, 'Official general-image Effort checkpoint; resize 224, CLIP normalization'


def build_fatformer():
    package('fatformer_models', UP / 'fatformer/models')
    mod = module('fatformer_models.clip_models', UP / 'fatformer/models/clip_models.py')
    args = SimpleNamespace(num_classes=2, num_vit_adapter=3, num_context_embedding=8,
        init_context_embedding='', hidden_dim=768, clip_vision_width=1024,
        frequency_encoder_layer=2, decoder_layer=4, num_heads=12)
    # The upstream loader accepts a local filename; avoid its relative pretrained/ path.
    model = mod.CLIPModel(str(CACHE / 'clip/ViT-L-14.pt'), args).float()
    state = load_state(checkpoint_path('fatformer'))['model']
    model.load_state_dict(state, strict=True)
    transform = T.Compose([T.Resize((256, 256)), T.CenterCrop(224), T.ToTensor(),
                           T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return model, transform, False, 'Official FatFormer evaluation transforms: resize256x256/crop224/ImageNet norm'


def spai_components():
    package('spai', UP / 'spai/spai')
    config_module = module('spai.config', UP / 'spai/spai/config.py')
    config = config_module.get_custom_config(str(UP / 'spai/configs/spai.yaml'))
    package('spai.models', UP / 'spai/spai/models')
    sid = module('spai.models.sid', UP / 'spai/spai/models/sid.py')
    return config, sid


class SPAIAdapter(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config
    def forward(self, x):
        if self.training:
            return self.model(x)
        # Official arbitrary-resolution evaluation is a list of unresized images.
        return self.model([image.unsqueeze(0) for image in x], feature_extraction_batch_size=4)


def build_spai():
    config, sid = spai_components()
    model = sid.build_mf_vit(config)
    saved = load_state(checkpoint_path('spai'))
    state = saved.get('model', saved.get('state_dict', saved))
    model.load_state_dict(state, strict=True)
    package('spai.data', UP / 'spai/spai/data')
    data = module('spai.data.data_finetune', UP / 'spai/spai/data/data_finetune.py')
    augmentation = data.build_transform(False, config)
    import numpy as np
    def transform(image):
        return augmentation(image=np.asarray(image))['image']
    return SPAIAdapter(model, config), transform, True, 'Official SPAI original-resolution [0,1] spectral patches and spectral-context attention'


def build_drct(name):
    import timm
    import clip
    from unittest.mock import patch
    package('drct_network', UP / 'drct/network')
    mod = module('drct_network.models', UP / 'drct/network/models.py')
    saved = load_state(checkpoint_path(name))
    state = saved.get('state_dict', saved.get('model', saved))
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    backbone = 'convnext_base_in22k' if '_convnext_' in name else 'clip-ViT-L-14'
    # ConvNeXt release has complete weights. CLIP initializes from our local backbone.
    original_load = clip.load
    def local_load(*args, **kwargs):
        return original_load(str(CACHE / 'clip/ViT-L-14.pt'), device='cpu', jit=False)
    with patch.object(clip, 'load', local_load):
        model = mod.ContrastiveModels(backbone, pretrained=False, embedding_size=1024,
                                     freeze_extractor='_clip_' in name)
    model.load_state_dict(state, strict=True)
    transform_mod = module('drct_official_transforms', UP / 'drct/data/transform.py')
    alb = transform_mod.create_val_transforms(size=224, is_crop=True)
    import numpy as np
    def transform(image):
        return alb(image=np.asarray(image))['image']
    return model, transform, False, 'Official DRCT padded center crop224, ImageNet normalization (including CLIP variant)'


def build_extra(name, device):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if name.startswith('npr'):
        result = build_npr(name)
    elif name.startswith('effort_'):
        result = build_effort(name)
    elif name == 'fatformer':
        result = build_fatformer()
    elif name == 'spai':
        result = build_spai()
    elif name.startswith('drct_'):
        result = build_drct(name)
    else:
        raise ValueError(name)
    model, transform, binary, description = result
    model.eval().to(device)
    return model, transform, dict(binary=binary, transform=description, device=device,
        strict_state_dict=True, precision='float32', checkpoint=str(checkpoint_path(name)),
        score='sigmoid(fake logit)' if binary else 'softmax(class1=fake)')
