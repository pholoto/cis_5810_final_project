"""Validate DRCT reconstructed training images without crossing the stacking split."""
import hashlib
import json
from pathlib import Path
from .config import ROOT
from .manifests import manifest_digest


def training_rows(rows, manifest):
    manifest = Path(manifest)
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    originals = {r['sha256']: r for r in rows}
    if len(originals) != len(rows) or {r['sha256'] for r in records} != set(originals) or len(records) != len(rows):
        raise ValueError('DRCT reconstructions must cover exactly the detector-training images; stacking/test images are forbidden')
    metadata = json.loads(manifest.with_suffix('.protocol.json').read_text())
    if metadata.get('upstream_recipe') != 'DRCT-50step-empty-prompt-guidance7.5-seed2023':
        raise ValueError('Unknown reconstruction procedure; use scripts/prepare_drct_reconstructions.py')
    if metadata.get('manifest_sha256') != manifest_digest(manifest):
        raise ValueError('Reconstruction manifest changed')
    reconstructed = []
    for record in records:
        image = ROOT / record['reconstruction_path']
        with image.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != record['reconstruction_sha256']:
            raise ValueError(f'Reconstructed image changed: {image}')
        source = originals[record['sha256']]
        # Both real and fake reconstructions have label 1 in the official DRCT objective.
        reconstructed.append(dict(source, path=str(image), sha256=actual, label=1,
                                  reconstruction_of=record['sha256']))
    return rows + reconstructed
