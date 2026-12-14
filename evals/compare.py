"""Run the domain prompts and save per-task observations for review."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageOps
from backend.compare import compare

ROOT = Path(__file__).resolve().parents[1]


def main(baseline=True, selected=None):
    cases = json.loads((ROOT / 'evals/domain_examples.json').read_text())['cases']
    if selected:
        unknown = set(selected)-{c['id'] for c in cases}
        if unknown:
            raise ValueError('Unknown photo IDs: '+', '.join(sorted(unknown)))
        cases=[case for case in cases if case['id'] in selected]
    output = ROOT/'comparisons'
    output.mkdir(exist_ok=True)
    failed = False
    for case in cases:
        with Image.open(ROOT / case['image']) as image:
            source = ImageOps.exif_transpose(image).convert('RGB')
            source.thumbnail((1280, 1280))
            steps = compare(source, case['query'], baseline=baseline)
        failed |= any(step['status'] != 'ok' for step in steps)
        (output / (case['id'] + '.json')).write_text(
            json.dumps(dict(case=case, steps=steps), ensure_ascii=False, indent=2))
        print(case['id'], [(s['task'], s['status']) for s in steps], flush=True)
    return int(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-baseline', action='store_true')
    parser.add_argument('--case', action='append', help='Repeat to rerun specific photo IDs')
    args=parser.parse_args()
    raise SystemExit(main(not args.skip_baseline,args.case))
