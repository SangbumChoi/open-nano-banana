"""Check prompt coverage independently of model execution status."""
import argparse
import json
import re
import unicodedata
from backend.vision_tools import decode
from backend.compare import ocr_evidence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT/'evals/domain_examples.json').read_text())['cases']


PROBES = json.loads((ROOT/'evals/domain_probes.json').read_text())


def normalize(text):
    return ''.join(ch for ch in unicodedata.normalize('NFKD',text.casefold()) if ch.isalnum())


def spot_checks(probe, steps):
    width,height = probe['size']
    hits = {point[0]:False for point in probe['points']}
    for step in steps:
        if not step.get('accepted') or not step['task'].startswith('segment '):
            continue
        for row in step['output']:
            if row['score'] < .5:
                continue
            mask = decode(row['mask_png_base64'])
            sx,sy = mask.width/width,mask.height/height
            for name,pattern,x,y,r in probe['points']:
                if not re.search(pattern,row['label'],re.I):
                    continue
                crop = mask.crop((int((x-r)*sx),int((y-r)*sy),int((x+r+1)*sx),int((y+r+1)*sy)))
                if crop.getbbox():
                    hits[name] = True
    return hits


def audit(case, steps):
    required = set(case['tasks'])
    errors = [s['task'] for s in steps if s['status'] != 'ok']
    if len(steps) > 32:
        errors.append('tool budget exceeded')
    ok = [s for s in steps if s['status']=='ok']
    masks = {}
    review = []
    for step in ok:
        if step['task'].startswith('segment ') and step.get('accepted') and step.get('output'):
            target = step['task'][8:]
            masks[target] = len(step['output'])
            if step.get('review'):
                review.append('low confidence '+target)
            if step.get('concept',target).lower()!=target.lower():
                errors.append(target+' replaced by '+step['concept'])
    attempted = {s['task'][8:] for s in ok if s['task'].startswith('segment ')}
    for target in sorted(attempted-set(masks)):
        review.append('no mask for '+target)
    if 'regions' in required and not masks:
        errors.append('missing masks')
    def text(tasks):
        return next((s['output'].strip() for s in reversed(ok)
                     if s['task'] in tasks and isinstance(s.get('output'),str) and s['output'].strip()),'')
    ocr = text({'ocr','ocr contrast'})
    text_evidence = ocr_evidence(ocr)
    if 'ocr_warning' in text_evidence:
        review.append(text_evidence['ocr_warning'])
    ocr = text_evidence['ocr']
    if 'ocr' in required and not ocr:
        errors.append('missing OCR')
    answer = text({'answer'})
    if 'caption' in required and not answer:
        errors.append('missing final answer')
    if answer.startswith('{') and '"boxes"' in answer:
        errors.append('tool data returned instead of prose')
    if answer and answer[-1] not in '.!?。！？)\"':
        review.append('check answer ending')
    probe = PROBES.get(case.get('id'))
    hits = spot_checks(probe,ok) if probe else {}
    if probe and 'text' in probe:
        hits['OCR '+probe['text']] = normalize(probe['text']) in normalize(ocr)
    review.extend('missed '+label for label,hit in hits.items() if not hit)
    return dict(errors=errors,review=review,masks=masks,ocr=ocr,answer=answer,spots=hits,
                pending=case['checks_pending'])


def main(strict_spots=False):
    folder = ROOT/'comparisons'
    report = {}
    lines = ['# Uploaded prompt checks','','Counts are proposals. Provisional spot checks use manually selected points and text from these photos. A hit does not establish full mask accuracy.','']
    for case in CASES:
        name=case['id']
        path=folder/(name+'.json')
        data=json.loads(path.read_text()) if path.exists() else {}
        steps=data.get('steps',[]) if data.get('case')==case else []
        row=report[name]=audit(case,steps)
        lines.extend(['## '+name,'',case['query'],'',
                      'Masks — '+(', '.join(f'{k} × {v}' for k,v in row['masks'].items()) or 'none'),''])
        lines.extend(['Visual spot checks — '+', '.join(label+(' ✓' if hit else ' ✗') for label,hit in row['spots'].items()),''])
        if 'ocr' in case['tasks']:
            lines.extend(['OCR','',*('    '+line for line in (row['ocr'] or 'missing').splitlines()),''])
        lines.extend(['Model answer','',*('    '+line for line in row['answer'].splitlines()),''])
        lines.extend(['Evidence checks — '+(', '.join(row['errors']+row['review']) or 'complete'),'',
                      'Needs verification — '+', '.join(row['pending']),''])
        print(name,row['masks'],row['errors'],row['review'])
    overview = ['| Photo | Outputs | Spot checks | Missed checks |','|---|---|---:|---|']
    for name,row in report.items():
        hits=row['spots']
        missing=', '.join(k for k,v in hits.items() if not v)
        status='missing or invalid' if row['errors'] else 'present'
        overview.append(f"| [{name}]({name}.json) | {status} | {sum(hits.values())}/{len(hits)} | {missing or '—'} |")
    lines[4:4]=overview+['']
    folder.mkdir(exist_ok=True)
    (folder/'domain-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (folder/'domain-audit.md').write_text('\n'.join(line.rstrip() for line in lines))
    failures=any(r['errors'] for r in report.values())
    spots=[hit for r in report.values() for hit in r['spots'].values()]
    print(f'Spot checks: {sum(spots)}/{len(spots)}')
    return int(failures or (strict_spots and not all(spots)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--strict-spots',action='store_true',help='Fail for any missed provisional point or OCR check')
    raise SystemExit(main(parser.parse_args().strict_spots))
