"""Run pretrained voting, pretrained stacking, or fine-tuning plus stacking."""
import argparse
from pathlib import Path
import subprocess
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_detector.config import MODELS, ALL_MODELS

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['voting', 'pretrained', 'finetuned'], default='pretrained')
    parser.add_argument('--gpu-index', type=int, default=0)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--models', nargs='+', choices=ALL_MODELS, help='Explicit detector order; default: originals plus downloaded compatible additions')
    selection.add_argument('--include-npr', action='store_true', help='Use the original seven detectors plus NPR')
    parser.add_argument('--output', type=Path, help='Use a separate output folder')
    parser.add_argument('--reconstructions', type=Path, help='DRCT reconstructed detector-training manifest')
    args = parser.parse_args()
    if args.gpu_index < 0:
        parser.error('--gpu-index must be nonnegative')

    def execute(*command):
        subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, check=True)

    execute('scripts/prepare_wildfc.py')
    if args.mode == 'finetuned' and args.reconstructions is None:
        default_reconstructions = ROOT / 'data/wildfc/drct_reconstructions/manifest.jsonl'
        if default_reconstructions.is_file():
            args.reconstructions = default_reconstructions
    folder = {'voting': 'pretrained_voting', 'pretrained': 'pretrained_meta',
              'finetuned': 'finetuned_meta'}[args.mode]
    output = (args.output or ROOT / 'reports' / folder).resolve()
    from ai_detector.additional_models import available_extras, training_blocker
    available, excluded = available_extras(finetune=args.mode == 'finetuned', reconstructions=args.reconstructions)
    selected = args.models or (MODELS + ['npr'] if args.include_npr else MODELS + available)
    if args.mode == 'finetuned':
        for name in selected:
            reason = training_blocker(name, args.reconstructions)
            if reason:
                parser.error(name + ': ' + reason)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'model_selection.json').write_text(json.dumps({'selected': selected, 'excluded': excluded if not args.models and not args.include_npr else {}}, indent=2))
    print('Selected detectors:', ', '.join(selected), flush=True)
    if not args.models and not args.include_npr:
        for name, reason in excluded.items():
            print('Excluded', name + ':', reason, flush=True)
    if args.mode == 'finetuned':
        command = ['-m', 'ai_detector.finetune', '--gpu-index', args.gpu_index, '--output', output, '--models', *selected]
        if args.reconstructions:
            command += ['--reconstructions', args.reconstructions]
        execute(*command)
    else:
        manifest = ROOT / 'data/wildfc/ensemble_split/all.jsonl'
        predictions = ROOT / '.cache/predictions/pretrained'
        execute('-m', 'ai_detector', '--manifest', manifest, '--output', predictions,
                '--device', 'cuda:0', '--gpu-index', args.gpu_index, '--scores-only', '--models', *selected)
        module = 'ai_detector.ensemble' if args.mode == 'voting' else 'ai_detector.classical_ensemble'
        command = ['-m', module, '--manifest', manifest, '--predictions', predictions, '--output', output, '--models', *selected]
        if args.mode == 'voting':
            command += ['--mode', 'voting']
        execute(*command)
    print(f'Results: {output / "summary.png"}')


if __name__ == '__main__':
    main()
