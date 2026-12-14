"""Offline models behind a loopback API. Check masks, RGBA pixels and command targets."""
from pathlib import Path
import base64
import io
import json
import time

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def check(api, profile, name, file):
    data = file.read_bytes()
    t0 = time.perf_counter()
    response = api.post('/studio/import', files={'image': (file.name, data)}, data={'profile': profile})
    response.raise_for_status()
    scene = response.json()
    layers = scene['layers']
    canvas = Image.new('RGBA', (scene['width'], scene['height']))
    catalog = []
    for i, layer in enumerate(layers):
        layer['id'] = 'L' + str(i + 1)
        item = {k: v for k, v in layer.items() if k != 'png'}
        catalog.append(dict(**item, visible=True))
    for layer in reversed(layers):
        tile = Image.open(io.BytesIO(base64.b64decode(layer['png'])))
        layer['alpha'] = tile.getchannel('A')
        canvas.alpha_composite(tile, tuple(layer['box'][:2]))

    def at(x, y):
        result = []
        for layer in layers:
            l, t, r, b = layer['box']
            if layer['kind'] == 'object' and l <= x < r and t <= y < b and layer['alpha'].getpixel((x-l, y-t)):
                result.append(layer['id'])
        return result

    result = dict(profile=profile, fixture=name, seconds=round(time.perf_counter()-t0, 2),
                  layers=catalog, warnings=scene['warnings'], queries=[])
    checks = {'lossless': canvas.tobytes() == Image.open(file).convert('RGBA').tobytes()}
    if name == 'cats':
        left, right = at(100, 200), at(450, 220)
        checks['separate'] = len(left) == len(right) == 1 and left != right
        requests = [('Blur the cat on the right by 10 px', 'blur', right, 'value', 10),
                    ('왼쪽 고양이만 흑백으로 바꿔줘', 'grayscale', left, None, None)]
    else:
        can = at(760, 230)
        text = [r['id'] for r in layers if r.get('text') == 'ZEST']
        checks['lettering'] = len(text) == 1
        checks['can'] = len(can) == 1 and can == at(760, 652)
        requests = [('Make the can mint green', 'recolor', can, 'color', '#98ff98'),
                    ('Change the label to SUN', 'text', text, 'text', 'SUN'),
                    ('What does the label say?', 'answer', [], 'answer', 'ZEST')]
    for query, action, ids, field, expected in requests:
        response = api.post('/studio/query', files={'image': (file.name, data)}, data={
            'query': query, 'profile': profile, 'layers': json.dumps(catalog)})
        response.raise_for_status()
        answer = response.json()
        extra = answer.pop('layers')
        checks[query] = (not extra and answer['action'] == action and answer['ids'] == ids and
                         (not field or (expected in answer.get(field, '') if field == 'answer'
                                        else expected == answer.get(field))))
        result['queries'].append(dict(prompt=query, result=answer, additional_layers=len(extra)))
    result['checks'] = checks
    print(profile, name, checks, flush=True)
    return result


if __name__ == '__main__':
    output = ROOT / 'comparisons/studio/report.json'
    output.parent.mkdir(exist_ok=True)
    rows = []
    with httpx.Client(base_url='http://127.0.0.1:8000', timeout=400, trust_env=False) as client:
        for preset in ('samtok', 'compact'):
            for label, path in [('citrus', 'frontend/studio/citrus.png'), ('cats', 'evals/fixtures/cats.png')]:
                rows.append(check(client, preset, label, ROOT / path))
                output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    if not all(all(row['checks'].values()) for row in rows):
        raise SystemExit('Some fixture checks failed. See comparisons/studio/report.json')
