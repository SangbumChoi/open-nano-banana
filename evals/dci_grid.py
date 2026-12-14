"""Measure per-cell OCR via the Studio grid endpoint."""
import json
from pathlib import Path
import httpx
from PIL import Image, ImageDraw

EXPECTED = ['LOT A', 'PASS', '', 'LOT B', 'PASS', 'HOLD']


def fixture():
    im = Image.new('RGB',(721,257),'white')
    for i,word in enumerate(EXPECTED):
        ImageDraw.Draw(im).text((i%3*240+120,i//3*128+64),word,fill='#142b54',anchor='mm',font_size=44)
    return im


def test():
    image=fixture()
    folder=Path('outputs/dci')
    folder.mkdir(exist_ok=True,parents=True)
    image.save(folder/'grid.png')
    with httpx.Client(base_url='http://127.0.0.1:8000',timeout=400,trust_env=False) as api:
        for profile in ('compact','samtok'):
            response=api.post('/studio/grid',files={'image':('grid.png',(folder/'grid.png').read_bytes())},
                              data={'profile':profile,'rows':2,'columns':3})
            response.raise_for_status()
            scene=response.json()
            assert scene['profile']==profile
            (folder/f'grid-{profile}.json').write_text(json.dumps(scene))
            print(profile,[(l['grid']['id'],l['text']) for l in scene['layers'][:-1]],scene['warnings'],flush=True)


if __name__=='__main__':
    test()
