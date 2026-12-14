"""Collect real, reusable Studio scenes. No weights or private inputs in reports."""
from pathlib import Path
import json
import io
import time
import hashlib
import argparse
import httpx
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'outputs/dci'


def cases():
    for case in json.loads((ROOT/'evals/domain_examples.json').read_text())['cases']:
        with Image.open(ROOT/case['image']) as original:
            im = ImageOps.exif_transpose(original).convert('RGB')
            im.thumbnail((640,640))
            yield case['id'], im, []
    for n in (4, 5, 6):
        im = Image.new('RGB', (576,384), '#d9e1e4')
        draw = ImageDraw.Draw(im)
        centers = []
        for i in range(n):
            x,y = 96+192*(i%3),96+192*(i//3)
            centers.append((x,y))
            draw.ellipse((x-56,y-56,x+56,y+56),fill='#294367')
            draw.ellipse((x-22,y-22,x+22,y+22),fill='#d9e1e4')
        yield f'washer-tray-{n}',im,centers


def key(name, image, profile):
    digest = hashlib.sha256(image.tobytes()+str(image.size).encode()).hexdigest()[:12]
    return CACHE / f'{name}-{profile}-{digest}.json'


def collect(refresh=False):
    CACHE.mkdir(parents=True,exist_ok=True)
    with httpx.Client(base_url='http://127.0.0.1:8000',timeout=400,trust_env=False) as client:
        for name,image,centers in reversed(list(cases())):
            data=io.BytesIO()
            image.save(data,format='PNG')
            for profile in ('samtok','compact'):
                path=key(name,image,profile)
                if path.exists() and not refresh:
                    continue
                start=time.monotonic()
                try:
                    resp=client.post('/studio/import',files={'image':('input.png',data.getvalue())},data={'profile':profile})
                    resp.raise_for_status()
                    scene=resp.json()
                    assert scene['profile']==profile
                    scene['seconds']=round(time.monotonic()-start,2)
                    tmp=path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(scene))
                    tmp.replace(path)
                    print(name,profile,scene['seconds'],[l['name'] for l in scene['layers']],flush=True)
                except Exception as e:
                    print(name,profile,'ERROR',e,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--refresh',action='store_true')
    collect(parser.parse_args().refresh)
