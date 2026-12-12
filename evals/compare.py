"""Run the domain prompts and save per-task observations for review."""
import json
from pathlib import Path
from PIL import Image
from backend.compare import compare

ROOT = Path(__file__).resolve().parents[1]


def main():
    cases = json.loads((ROOT / 'evals/domain_examples.json').read_text())['cases']
    output = Path('comparisons')
    output.mkdir(exist_ok=True)
    failed = False
    for case in cases:
        with Image.open(ROOT / case['image']) as image:
            steps = compare(image.convert('RGB'), case['query'], baseline=True)
        failed |= any(step['status'] != 'ok' for step in steps)
        (output / (case['id'] + '.json')).write_text(
            json.dumps(dict(case=case, steps=steps), ensure_ascii=False, indent=2))
        print(case['id'], [(s['task'], s['status']) for s in steps], flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
