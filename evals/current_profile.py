"""Real-weight local regression for the upgraded VLM/SAM3/DA3 profile."""
import base64
import io
import json
from pathlib import Path
import sys
import time

import requests
from PIL import Image, ImageDraw
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'comparisons/current-profile'
API = 'http://127.0.0.1:8000'


def run(query, image):
    encoded = io.BytesIO(); image.save(encoded,format='PNG')
    started = time.monotonic()
    response = requests.post(API+'/run',data={'query':query}, files={'image':('input.png',encoded.getvalue(),'image/png')},timeout=600)
    response.raise_for_status()
    result = response.json()
    result['wall_seconds'] = round(time.monotonic()-started,2)
    return result


def wait_for_weights():
    for model in ['mlx-community/Qwen3.5-4B-4bit','facebook/sam3']:
        deadline=time.monotonic()+1800
        print('Waiting for',model,flush=True)
        while time.monotonic()<deadline:
            try:
                hf_hub_download(model,'model.safetensors',local_files_only=True)
                print('Cached',model,flush=True)
                break
            except Exception:
                time.sleep(5)
        else:
            raise TimeoutError('Weights still unavailable: '+model)


def save(name, result):
    (DEST/(name+'.json')).write_text(json.dumps(result,indent=2))
    print(name, [(x['task'],x['status']) for x in result.get('trace',[])],flush=True)
    assert all(x['status']=='ok' for x in result['trace']), 'See '+name+'.json'


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    wait_for_weights()
    health=requests.get(API+'/health',timeout=10).json()
    assert health['profile']['vlm']=='Qwen/Qwen3.5-4B'
    assert health['vlm_runtime']['checkpoint']=='mlx-community/Qwen3.5-4B-4bit'
    report={'profile':health,'checks':[]}
    soccer=Image.open(ROOT/'evals/domain_images/IMG_2744.webp').convert('RGB')
    caption=run('Describe this image in one sentence.',soccer)
    save('caption',caption)
    text=caption['outputs']['caption_1']['output']['answer']
    assert any(x in text.lower() for x in ['soccer','football','ball','field']),text
    report['checks'].append('Qwen3.5-4B visual answer on soccer photo')
    ocr_image=Image.new('RGB',(640,240),'white')
    ImageDraw.Draw(ocr_image).text((35,85),'OPEN NANA TEST',fill='black',font_size=52)
    ocr_image.save(DEST/'ocr-input.png')
    ocr=run('Read all visible text. Return only the transcription.',ocr_image)
    save('ocr',ocr)
    transcription=ocr['outputs']['ocr_1']['output']['text']
    assert 'OPEN NANA TEST' in transcription.upper(),transcription
    report['checks'].append('Same VLM reads exact synthetic text')
    regions=run('Segment the ball.',soccer)
    save('regions',regions)
    rows=regions['outputs']['regions_1']['output']
    assert rows,'SAM3 returned no masks'
    hits=[]
    for index,row in enumerate(rows):
        mask=Image.open(io.BytesIO(base64.b64decode(row['mask_png_base64']))).convert('L')
        assert mask.size==soccer.size
        mask.save(DEST/f'ball-{index}.png')
        hits.append(mask.getpixel((526,559))>=128)
    assert any(hits),'No SAM3 mask covered the annotated ball point'
    report['checks'].append('SAM3 mask covers annotated soccer ball point')
    spatial=run('Which ball is nearest?',soccer)
    save('spatial',spatial)
    assert [x['task'] for x in spatial['plan']]==['regions','depth','synthesis']
    depth=spatial['outputs']['depth_1']['output']
    assert depth['range'][1]>depth['range'][0]
    assert depth['region_depths'],'Depth did not reuse SAM3 regions'
    assert spatial['outputs']['synthesis_1']['output']['candidates']
    report['checks'].append('SAM3 → DA3 region depth → Qwen synthesis DAG')
    stream=io.BytesIO();ocr_image.save(stream,format='PNG')
    response=requests.post(API+'/compare',data={'query':'Read the visible text.', 'baseline':'true'},files={'image':('ocr.png',stream.getvalue(),'image/png')},timeout=600)
    response.raise_for_status()
    comparison=response.json()
    (DEST/'vlm-routing.json').write_text(json.dumps(comparison,indent=2))
    print('compare',[(s['task'],s['status']) for s in comparison],flush=True)
    assert all(s['status']=='ok' for s in comparison)
    assert any(s['task']=='visual router' for s in comparison)
    assert any(s['task']=='ocr' and 'OPEN NANA TEST' in s['output'].upper() for s in comparison)
    assert any(s['task']=='answer' for s in comparison)
    report['checks'].append('VLM routing → VLM OCR → final answer and independent VLM baseline')
    report['status']='passed'
    (DEST/'report.json').write_text(json.dumps(report,indent=2))
    print('PASS current VLM model profile',flush=True)


if __name__=='__main__':
    main()
