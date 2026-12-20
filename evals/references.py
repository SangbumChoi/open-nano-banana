"""Reproducible image and multi-frame evaluation with per-asset provenance."""
import argparse
import hashlib
import re
import json
from pathlib import Path
from evals.reference_review import review
import subprocess

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/references'
CASES = json.loads(Path(__file__).with_suffix('.json').read_text())
MODEL = 'allenai/Molmo3-4B'
REVISION = '59552be9728184f8ed4a852100119619032ee864'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def extract(case,fetch=False):
    path = OUT/case['local']
    if not path.exists() and fetch and 'url' in case:
        tmp = path.with_suffix('.part')
        subprocess.run(['curl','-fLsS','--retry','2',case['url'],'-o',str(tmp)],check=True)
        if digest(tmp)!=case['sha256']:
            raise ValueError('Source checksum mismatch')
        tmp.replace(path)
    if not path.exists():
        if 'url' in case:
            raise FileNotFoundError(path)
        return dict(**case,status='awaiting image export'),[]
    checksum = digest(path)
    if checksum!=case.get('sha256',checksum):
        raise ValueError('Source checksum mismatch for '+case['id'])
    if 'frames' not in case:
        return dict(**case,status='imported',sha256=checksum),[Image.open(path).convert('RGB')]
    video = cv2.VideoCapture(str(path))
    frames,images = [],[]
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS)-case['fps'])>.001:
            raise ValueError('Unexpected video or frame rate')
        for n in case['frames']:
            video.set(cv2.CAP_PROP_POS_FRAMES,n)
            ok,frame = video.read()
            if not ok or round(video.get(cv2.CAP_PROP_POS_FRAMES))!=n+1:
                raise ValueError(f'Could not decode frame {n}')
            image = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            name = f"{case['id']}-{n}.png"
            image.save(OUT/name)
            images.append(image)
            frames.append(dict(index=n,seconds=n/case['fps'],file=name,sha256=digest(OUT/name)))
    finally:
        video.release()
    return dict(**case,status='imported',samples=frames),images


def load_model(raw=False):
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText
    torch.set_num_threads(6)
    processor = AutoProcessor.from_pretrained(MODEL,revision=REVISION)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = AutoModelForImageTextToText.from_pretrained(MODEL,revision=REVISION,
            dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False).eval().to(device)

    if raw:
        return processor,model
    @torch.inference_mode()
    def infer(images,query):
        content = [dict(type='image',image=im) for im in images]+[dict(type='text',text=query)]
        inputs = processor.apply_chat_template([dict(role='user',content=content)],
            tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True).to(device)
        tokens = model.generate(**inputs,do_sample=False,max_new_tokens=24 if len(images)>1 else 512)
        return processor.decode(tokens[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
    return infer


def correct(answer,expected):
    text = answer.casefold().strip(' .!\n')
    if expected=='two':
        return bool(re.fullmatch(r'(?:2|two)(?: (?:opposing )?(?:gripper )?jaws(?: are visible(?: at the bottom of the first image)?)?)?',text))
    return text==expected


def run(fetch=False,infer=False):
    OUT.mkdir(exist_ok=True,parents=True)
    predict = load_model() if infer else None
    rows = []
    for case in CASES:
        row,images = extract(case,fetch)
        if predict and images:
            answer = predict(images,case['query'])
            row.update(answer=answer,model=MODEL,revision=REVISION)
            if 'expected' in case:
                row['passed'] = correct(answer,case['expected'])
                if case['id']=='pick':
                    reverse = predict(images[::-1],case['query'])
                    row['reverse'] = dict(indices=case['frames'][::-1],answer=reverse,
                                          expected='left',passed=correct(reverse,'left'))
        print(case['id'],row['status'],row.get('answer',''),flush=True)
        rows.append(row)
        (OUT/'report.json').write_text(json.dumps(rows,indent=2))
        review(rows,OUT)
    if any(r.get('passed') is False or r.get('reverse',{}).get('passed') is False for r in rows):
        raise SystemExit('Video response mismatch')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--infer',action='store_true')
    run(**vars(parser.parse_args()))
