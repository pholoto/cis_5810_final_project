"""Generate and validate DRCT reconstructions for the detector-training split."""
import argparse
import hashlib
import json
from pathlib import Path
from .config import ROOT, CACHE, UP, configure_environment
from .manifests import manifest_digest


def training_rows(rows, manifest):
    manifest = Path(manifest)
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    originals = {r['sha256']: r for r in rows}
    if len(originals) != len(rows) or {r['sha256'] for r in records} != set(originals) or len(records) != len(rows):
        raise ValueError('DRCT reconstructions must cover exactly the detector-training images; stacking/test images are forbidden')
    metadata = json.loads(manifest.with_suffix('.protocol.json').read_text())
    if metadata.get('upstream_recipe') != 'DRCT-50step-empty-prompt-guidance7.5-seed2023':
        raise ValueError('Unknown reconstruction procedure; use python -m ai_detector.reconstructions')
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT/'reports/finetuned_meta/splits/detector_train.jsonl')
    p.add_argument('--output', type=Path, default=ROOT/'data/wildfc/drct_reconstructions')
    p.add_argument('--diffusion-model', default='stable-diffusion-v1-5/stable-diffusion-inpainting')
    p.add_argument('--revision', required=True, help='Pinned Hugging Face commit SHA for the diffusion model')
    p.add_argument('--gpu-index', type=int, default=0)
    p.add_argument('--variant', default='fp16', help='Diffusers checkpoint variant')
    p.add_argument('--allow-gpu-sharing', action='store_true', help='Allow reconstruction alongside a detector worker; cap allocator at 7.5 GB')
    args = p.parse_args()
    if len(args.revision) != 40 or any(c not in '0123456789abcdef' for c in args.revision):
        p.error('--revision must be a commit SHA')
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    if not rows or any(r.get('training_role') != 'detector' or r['split'] != 'train' for r in rows):
        p.error('Only the reserved detector-training manifest is allowed')
    configure_environment(offline=False)
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_index)
    import torch
    import numpy as np
    from PIL import Image
    from diffusers import StableDiffusionInpaintPipeline
    from ai_detector.detectors import module
    import fcntl
    args.output.mkdir(parents=True,exist_ok=True)
    # Protect the output independently of the GPU lock, so the sequential
    # runner can wait for a concurrently launched reconstruction job safely.
    output_lock=(args.output/'generation.lock').open('w')
    fcntl.flock(output_lock,fcntl.LOCK_EX)
    manifest=args.output/'manifest.jsonl'
    protocol=manifest.with_suffix('.protocol.json')
    config=dict(upstream_recipe='DRCT-50step-empty-prompt-guidance7.5-seed2023',
                original_manifest_sha256=manifest_digest(args.manifest), diffusion_model=args.diffusion_model,
                revision=args.revision, variant=args.variant, max_size=1024)
    if protocol.exists():
        old=json.loads(protocol.read_text());completed_hash=old.pop('manifest_sha256',None)
        if old!=config:raise ValueError('Reconstruction settings changed; choose a new output')
        if completed_hash is not None:
            training_rows(rows,manifest)
            print('Reconstruction set already complete and verified',flush=True)
            return
    protocol.write_text(json.dumps(config,indent=2))
    # Serialize reconstruction generation with detector work on the selected GPU.
    with (CACHE/f'detectors/gpu{args.gpu_index}_inference.lock').open('w') as lock:
        if not args.allow_gpu_sharing:
            fcntl.flock(lock,fcntl.LOCK_EX)
        else:
            total=torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(7_500_000_000,int(total*.8))/total)
        pipe=StableDiffusionInpaintPipeline.from_pretrained(args.diffusion_model,revision=args.revision,
            variant=args.variant, use_safetensors=True,
            torch_dtype=torch.float16,cache_dir=str(CACHE/'diffusion'),safety_checker=None,
            requires_safety_checker=False).to('cuda:0')
        # One attention head per slice avoids multi-GB attention matrices on
        # 1024px inputs while sharing the GPU with detector fine-tuning.
        pipe.enable_attention_slicing('max')
        official=module('drct_official_reconstruction',UP/'drct/data/diffusion_rec.py')
        previous={r['sha256']:r for r in (json.loads(l) for l in manifest.read_text().splitlines())} if manifest.exists() else {}
        with manifest.open('a') as saved:
            for i,row in enumerate(rows):
                source=ROOT/row['path']
                assert hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256']
                target=args.output/(row['sha256']+'.png')
                if target.exists():
                    if row['sha256'] not in previous or hashlib.sha256(target.read_bytes()).hexdigest()!=previous[row['sha256']]['reconstruction_sha256']:
                        raise ValueError(f'Unverified existing reconstruction: {target}')
                else:
                    # Call the official preprocessing and inference helpers unchanged.
                    image,mask,shape=official.read_image(str(source),max_size=1024)
                    result=official.stable_diffusion_inpainting(pipe,image,mask,prompt='',steps=50,
                        height=image.shape[0],width=image.shape[1],seed=2023,guidance_scale=7.5)
                    result.crop((0,0,shape[1],shape[0])).save(target)
                record=dict(sha256=row['sha256'],reconstruction_path=str(target.resolve()),
                            reconstruction_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
                if row['sha256'] not in previous:
                    saved.write(json.dumps(record)+'\n');saved.flush()
                print(i+1,'/',len(rows),flush=True)
    config['manifest_sha256']=manifest_digest(manifest)
    protocol.write_text(json.dumps(config,indent=2))


if __name__=='__main__':
    main()
