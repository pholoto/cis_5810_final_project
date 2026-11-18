"""Download additional official detector releases with provenance records."""
import argparse
import concurrent.futures
import json
import zipfile
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.download_detector_weights import download
from ai_detector.config import CACHE

NPR_REV = '781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a'

def releases():
    jobs = []
    for file in ['NPR.pth', 'model_epoch_last_3090.pth']:
        jobs.append(('NPR ' + file, CACHE / 'detectors/npr' / file,
                     f'https://raw.githubusercontent.com/chuangchuangtan/NPR-DeepfakeDetection/{NPR_REV}/{file}',
                     {'NPR.pth':'3939297e9399e0b992f87211610769d87d899de50d56da0204d6cbda2d483a53',
                      'model_epoch_last_3090.pth':'b67a91555ce786a6d0463ff0cb2b0b874d1c3f971b0e3febd2ae5618a80f7e8a'}[file]))
    for name, family, file_id in [
        ('genimage', 'effort', '1UXf1hC9FC1yV93uKwXSkdtepsgpIAU9d'),
        ('chameleon', 'effort', '1GlJ1y4xmTdqV0FfIcyBwNNU6cQird9DR'),
        ('faceforensics', 'effort', '1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI'),
        ('fatformer', 'fatformer', '1Q_Kgq4ygDf8XEHgAf-SgDN6Ru_IOTLkj'),
        ('spai', 'spai', '1vvXmZqs6TVJdj8iF1oJ4L_fcgdQrp_YI'),
    ]:
        jobs.append((family + ' ' + name, CACHE / f'detectors/{family}/{name}.pth',
                     f'https://drive.google.com/uc?export=download&id={file_id}', None))
    jobs.append(('DRCT released archive', CACHE / 'detectors/drct/pretrained.zip',
                 'https://modelscope.cn/datasets/BokingChen/DRCT-2M/resolve/ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9/pretrained.zip',
                 '235c006947cb87a44425afc1480f74f0a25713095686a6d0c10d3495c08dd046'))
    return jobs


def extract_drct(archive):
    output = archive.parent / 'unpacked'
    output.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            path = Path(entry.filename)
            if not path.parts or path.is_absolute() or '..' in path.parts or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe checkpoint archive member: ' + entry.filename)
            if entry.is_dir() or not path.suffix.lower() in {'.pt', '.pth'}:
                continue
            target = output / path
            if target.is_file() and target.stat().st_size == entry.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + '.tmp')
            with source.open(entry) as src, temporary.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            temporary.replace(target)
    print('Extracted DRCT checkpoints:', len(list(output.rglob('*.pth'))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['npr', 'effort', 'spai', 'fatformer', 'drct'])
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    jobs = [j for j in releases() if not args.only or j[1].parent.name == args.only]
    failures = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(download, j): j[0] for j in jobs}
        for future in concurrent.futures.as_completed(pending):
            try:
                result = future.result()
                if pending[future].startswith("DRCT"):
                    extract_drct(ROOT / result["path"])
            except Exception as exc:
                failures[pending[future]] = str(exc)
                print('FAILED', pending[future], str(exc), flush=True)
    (CACHE / 'extra_checkpoint_downloads.json').write_text(json.dumps(failures, indent=2))
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
