"""Checkpoint and inference provenance used to validate prediction caches."""
from pathlib import Path
from .config import ROOT, UP
from .manifests import manifest_digest


def inference_signature(name, device):
    from .finetune import base_signature
    family = ('npr' if name.startswith('npr') else 'aide' if name.startswith('aide_')
              else 'effort' if name.startswith('effort_') else 'drct' if name.startswith('drct_')
              else {'universalfakedetect': 'ufd'}.get(name, name))
    paths = [Path(__file__).with_name(n) for n in ('detectors.py', 'additional_models.py')]
    revision = UP / family / 'REVISION'
    if revision.is_file():
        paths.append(revision)
    if name == 'spai':
        paths.append(UP / 'spai/configs/spai.yaml')
    return {'model': name, 'device': device, 'weights': base_signature(name),
            'code': {str(p.relative_to(ROOT)): manifest_digest(p) for p in paths}}
