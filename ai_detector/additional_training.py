"""Per-family training recipes, imported augmentations, and prerequisites."""
import ast
import logging
import math
from types import SimpleNamespace
import numpy as np
import torch
from torchvision import transforms as T
from .config import UP, DEFAULT_FINETUNE_EPOCHS
from .detectors import module, package
from .additional_models import (IMAGENET_MEAN, IMAGENET_STD, CLIP_MEAN, CLIP_STD,
                                training_blocker, definitions)


def recipe(name, epochs=None):
    reason = training_blocker(name, reconstructions=True)
    if reason:
        raise ValueError(reason)
    if name.startswith('npr'):
        result = dict(family='npr', microbatch=32, effective_batch=32,
                      lr=2e-4, weight_decay=0., optimizer='adam', betas=[0.9,0.999],
                      schedule='npr_step', seed=100, sampling='shuffle',
                      upstream='npr/train.py; networks/trainer.py; README 4-class command')
    elif name.startswith('effort_'):
        result = dict(family='effort', microbatch=4, effective_batch=32,
                      lr=2e-4, weight_decay=5e-4, optimizer='adam', betas=[0.9,0.999],
                      schedule='constant', seed=1024, sampling='shuffle',
                      upstream='effort/DeepfakeBench/training/config/detector/effort.yaml')
    elif name == 'fatformer':
        result = dict(family='fatformer', microbatch=1, effective_batch=256,
                      lr=4e-4, weight_decay=0., optimizer='adam', betas=[.9,.999],
                      schedule='fatformer_step', seed=42, sampling='shuffle',
                      loss_precision='float32 (wavelet backward compatibility)',
                      upstream='FatFormer CVPR2024 paper sections 3 and 4.1; released forward Eq10/11',
                      implementation='Paper-derived WildFC fine-tuning; weight decay 0 and seed 42 are explicit defaults; released checkpoint retained')
    elif name == 'spai':
        result = dict(family='spai', microbatch=1, effective_batch=32,
                      lr=5e-4, weight_decay=.05, optimizer='native_spai',
                      warmup_lr=2.5e-7, min_lr=2.5e-7,
                      schedule='native_spai', seed=0, sampling='shuffle',
                      upstream='spai/configs/spai.yaml; spai/optimizer.py; spai/__main__.py')
    elif name.startswith('drct_'):
        result = dict(family='drct', microbatch=256 if '_clip_' in name else 64,
                      effective_batch=256 if '_clip_' in name else 64,
                      lr=1e-4, weight_decay=4e-5, optimizer='adamw', betas=[.9,.999],
                      schedule='drct_cosine5', feature_chunk_size=8 if '_clip_' in name else 4,
                      seed=2023, sampling='shuffle',
                      upstream='drct/scripts/train_contrastive.py; README ConvB/UnivFD commands')
    else:
        raise ValueError(name)
    result.update(smoothing=0., warmup_fraction=0.,
                  epochs=DEFAULT_FINETUNE_EPOCHS if epochs is None else epochs)
    return result


def trainable_model(model, name):
    if name == 'fatformer':
        # Shared module aliases point to the same Parameters. Freeze the CLIP
        # backbone, then enable its FAA modules and the external LGA modules.
        model.requires_grad_(True)
        model.clip_model.requires_grad_(False)
        for key, module_ in model.clip_model.named_modules():
            if key.endswith('forgery_aware_adapter'):
                module_.requires_grad_(True)
    elif name.startswith('effort_'):
        for key, param in model.named_parameters():
            param.requires_grad_(key.startswith('head.') or any(s in key for s in ['S_residual','U_residual','V_residual']))
    elif name == 'spai':
        model.model.freeze_backbone()
        model.model.get_vision_transformer().requires_grad_(False)
    elif name.startswith('drct_') and '_clip_' in name:
        model.model.model.requires_grad_(False)
    return model


def train_transform(name):
    if name.startswith('npr') or name == 'fatformer':
        # Same compose as upstream data/datasets.py. Its blur/JPEG call is commented out.
        return T.Compose([T.Resize((256,256)), T.RandomCrop(224),
                          T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(IMAGENET_MEAN,IMAGENET_STD)])
    if name.startswith('effort_'):
        import albumentations as A
        # Import the actual DeepfakeBench augmentation method without its registry/LMDB setup.
        source=ast.parse((UP/'effort/DeepfakeBench/training/dataset/abstract_dataset.py').read_text())
        cls=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='DeepfakeAbstractBaseDataset')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='init_data_aug_method')
        compatible = SimpleNamespace(**vars(A))
        if not hasattr(A, 'Cutout'):
            # Albumentations removed Cutout; reproduce its 8 fixed 8x8 holes.
            compatible.Cutout = lambda p=.5: A.CoarseDropout(max_holes=8,min_holes=8,max_height=8,min_height=8,max_width=8,min_width=8,fill_value=0,p=p)
        scope={'A':compatible}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'effort_official_augmentation','exec'),scope)
        augmentation=scope['init_data_aug_method'](None)
        norm=T.Compose([T.ToTensor(),T.Normalize(CLIP_MEAN,CLIP_STD)])
        import cv2
        def transform(image):
            resized=cv2.resize(np.asarray(image),(224,224),interpolation=cv2.INTER_CUBIC)
            return norm(augmentation(image=resized)['image'])
        return transform
    if name=='spai':
        from .additional_models import spai_components
        config,_=spai_components()
        package('spai.data', UP/'spai/spai/data')
        data=module('spai.data.data_finetune', UP/'spai/spai/data/data_finetune.py')
        augmentation=data.build_transform(True,config)
        def transform(image):
            # Official arbitrary-resolution training concatenates four independently
            # augmented 224px views horizontally and predicts one label per image.
            image=np.asarray(image)
            return torch.cat([augmentation(image=image)['image'] for _ in range(config.DATA.AUGMENTED_VIEWS)],dim=2)
        return transform
    if name.startswith('drct_'):
        data=module('drct_official_transforms',UP/'drct/data/transform.py')
        augmentation=data.create_train_transforms(size=224,is_crop=True)
        return lambda image: augmentation(image=np.asarray(image))['image']
    raise ValueError(name)


def optimizer(model, config):
    params=[p for p in model.parameters() if p.requires_grad]
    if config['optimizer']=='native_spai':
        native=model.config.clone();native.defrost()
        native.TRAIN.BASE_LR=config['lr']
        native.TRAIN.MIN_LR=config['min_lr']
        native.TRAIN.WARMUP_LR=config['warmup_lr']
        native.TRAIN.EPOCHS=config['epochs']
        native.freeze()
        module('spai.optimizer',UP/'spai/spai/optimizer.py')
        from spai.optimizer import build_optimizer
        result=build_optimizer(native,model.model,logging.getLogger('spai'),is_pretrain=False)
        return result
    cls=torch.optim.Adam if config['optimizer']=='adam' else torch.optim.AdamW
    return cls(params,lr=config['lr'],weight_decay=config['weight_decay'],betas=tuple(config['betas']))


def learning_rate(optimizer, config, epoch, step, total_updates):
    schedule=config['schedule']
    if schedule=='npr_step':
        # Upstream decays after zero-based epochs 10,20,30,40.
        factor=.9**max(0,(epoch-1)//10)
    elif schedule=='fatformer_step':
        factor=.9**(epoch//10)
    elif schedule=='drct_cosine5':
        # Official no-warmup branch calls CosineAnnealingLR(T_max=5) per minibatch.
        factor=(1+math.cos(math.pi*step/5))/2
    elif schedule=='constant':
        factor=1.
    elif schedule=='native_spai':
        # Equivalent timm cosine schedule, indexed in optimizer updates after accumulation.
        warmup=5*total_updates/config['epochs']
        minimum=config['min_lr']
        warmup_start=config['warmup_lr']
        for group in optimizer.param_groups:
            base=config['lr']*group.get('lr_scale',1.)
            value=warmup_start+(base-warmup_start)*step/max(1,warmup) if step<warmup else minimum+(base-minimum)*(1+math.cos(math.pi*step/total_updates))/2
            group['lr']=value
        return
    else:
        raise ValueError(schedule)
    for group in optimizer.param_groups:
        group['lr']=config['lr']*factor


def loss_for(model,x,y,name,config):
    if name == 'fatformer':
        # pytorch_wavelets' custom backward does not support mixed bf16/fp32
        # filters. Keep this forward/backward in float32, including DWT/IDWT.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.nn.functional.cross_entropy(model(x.float()).float(), y.long())
    if name.startswith('drct_'):
        if config.get('feature_chunk_size'):
            from torch.utils.checkpoint import checkpoint
            features=torch.cat([checkpoint(model.model,chunk,use_reentrant=False)
                                for chunk in x.split(config['feature_chunk_size'])],dim=0)
            logits=model.fc(features)
        else:
            logits,features=model(x,return_feature=True)
        from pytorch_metric_learning.losses import ContrastiveLoss
        # Default README recipe: alpha=.3, pos_margin=0, neg_margin=1, no miner/memory.
        return .7*torch.nn.functional.cross_entropy(logits.float(),y.long())+.3*ContrastiveLoss(pos_margin=0.,neg_margin=1.)(features.float(),y.long())
    logits=model(x)
    if name.startswith('npr') or name=='spai':
        return torch.nn.functional.binary_cross_entropy_with_logits(logits.flatten().float(),y.float())
    return torch.nn.functional.cross_entropy(logits.float(),y.long())
