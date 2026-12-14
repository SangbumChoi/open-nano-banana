"""Recompute only the final answer from the uploaded photo and saved tool calls."""
import json
import time
from pathlib import Path
from PIL import Image, ImageOps
from backend.compare import final_answer, region_evidence, ocr_evidence
from evals.domain_audit import ROOT, CASES


def refresh(case):
    path=ROOT/'comparisons'/(case['id']+'.json')
    data=json.loads(path.read_text())
    if data['case']!=case:
        raise ValueError('Saved prompt does not match '+case['id'])
    steps=data['steps']
    if steps[-1]['task']!='answer':
        raise ValueError('No final answer step for '+case['id'])
    regions={}
    evidence={}
    for step in steps[:-1]:
        if step['task'].startswith('segment '):
            key=step['task'][8:].casefold()
            if key not in regions or step.get('accepted'):
                regions[key]=step
        if step['task'] in ('ocr','ocr contrast'):
            evidence.update(ocr_evidence(step.get('output','')))
    evidence.update(region_evidence(regions))
    evidence['warnings']=[s['task'] for s in steps[:-1] if s.get('review')]
    with Image.open(ROOT/case['image']) as im:
        source=ImageOps.exif_transpose(im).convert('RGB')
        source.thumbnail((1280,1280))
        start=time.monotonic()
        answer=final_answer(source,case['query'],evidence)
    if not answer.strip():
        raise ValueError('Empty answer for '+case['id'])
    data.setdefault('previous_answer',steps[-1].copy())
    steps[-1].update(output=answer,ms=round(1000*(time.monotonic()-start)),status='ok',
                     reason='Resynthesized using saved localization and OCR calls')
    steps[-1].pop('error',None)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(path)
    print(case['id'],len(answer),answer[-60:],flush=True)


if __name__=='__main__':
    for case in CASES:
        refresh(case)
