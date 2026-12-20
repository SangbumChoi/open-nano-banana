"""Reproduce the Commons counting clips, then check manually reviewed landmarks."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from evals.references import digest
from evals.track_masks import track_counts
from inference import save_video, track_video

CASES = json.loads(Path(__file__).with_suffix('.json').read_text())
ROOT = Path(__file__).resolve().parents[1] / 'outputs/field'

# Approximate visible landmarks in resized source frames, in identity order.
# Only audit() reads these. The rightmost bottle is partially obscured.
MARKS = {
    'm1': (288, [
        [(35,160),(104,160),(170,160),(235,160),(284,140)],
        [(33,160),(104,160),(170,160),(235,160),(284,130)],
        [(28,160),(96,160),(161,160),(225,160),(282,120)],
        [(26,160),(94,160),(160,160),(226,160),(282,120)],
        [(25,160),(90,160),(155,160),(220,160),(265,55)],
    ]),
    'd2': (288, [[xy] for xy in [(134,36),(125,46),(122,68),(126,102),
                                 (137,144),(137,144),(126,102),(122,68),(125,46)]]),
    'p0': (372, [
        [(45,51),(170,63),(272,70)], [(73,43),(196,55),(289,61)],
        [(97,35),(215,47),(302,55)], [(117,31),(232,44),(315,49)],
        [(137,29),(249,40),(324,45)], [(154,28),(260,39),(332,44)],
        [(169,28),(273,38),(338,43)],
    ]),
}


def audit(key, scene):
    width, rows = MARKS[key]
    ratio = scene['width']/width
    order = None
    records = []
    counts = track_counts(scene['frames'])
    if counts['unique_ids'] != len(rows[0]):
        raise ValueError(f'{key} unexpected unique ID count {counts}')
    for n, (frame, marks) in enumerate(zip(scene['frames'],rows,strict=True)):
        if frame['index'] != n*12 or frame['time'] != n/2:
            raise ValueError('Incorrect source sampling')
        items = sorted(frame['items'],key=lambda item:item['point'][0])
        ids = [item['id'] for item in items]
        if order is None:
            order = ids
        if ids != order or len(set(ids)) != len(marks):
            raise ValueError(f'{key} missing, duplicate or switched ID at sample {n}')
        for item, (cx,cy) in zip(items,marks,strict=True):
            x,y,w,h = item['box']
            px,py = item['point']
            tile = cv2.imdecode(np.frombuffer(base64.b64decode(item['mask']),np.uint8),0)
            if not (0<=x<=px<x+w<=scene['width'] and 0<=y<=py<y+h<=scene['height']
                    and tile.shape==(h,w) and tile[py-y,px-x] and cv2.boundingRect(tile)==(0,0,w,h)):
                raise ValueError('Mask or box does not support its point')
            ys,xs = np.nonzero(tile)
            if np.min(np.hypot((xs+x)/ratio-cx,(ys+y)/ratio-cy))>4:
                raise ValueError(f'{key} sample {n} misses landmark {cx,cy}')
        records.append(dict(time=frame['time'],items=[{k:v for k,v in item.items() if k!='mask'}
                                                     for item in items]))
    return dict(counts=counts,observations=records)


def run(key, case, fresh):
    source = ROOT/(key+'.webm')
    clip = ROOT/(key+'.mp4')
    path = ROOT/key/'tracks.json'
    if fresh:
        if not source.exists():
            subprocess.run(['curl','-fLsS','--retry','2',case['url'],'-o',str(source)],check=True)
        if digest(source)!=case['sha256']:
            raise ValueError('Source checksum mismatch')
        subprocess.run(['ffmpeg','-loglevel','error','-y','-ss',str(case['start']),'-i',str(source),
                        '-t',str(case['duration']+.16),'-vf',case['filters']+',fps=24',
                        '-an','-crf','15',str(clip)],check=True)
        scene = track_video(clip,case['target'],duration=case['duration'])
        save_video(scene,path.parent)
    else:
        scene = json.loads(path.read_text())
    if digest(source)!=case['sha256'] or digest(clip)!=scene['source']['sha256']:
        raise ValueError('Clip or original file changed')
    raw = track_counts(scene['frames'])
    if key=='m1':
        if fresh:
            from evals.track_recovery import recover
            from evals.track_masks import load_sam
            scene = recover(scene,*load_sam())
            save_video(scene,ROOT/'m1-fixed')
        else:
            scene = json.loads((ROOT/'m1-fixed/tracks.json').read_text())
            if digest(clip)!=scene['source']['sha256']:
                raise ValueError('Different recovery input')
    result = audit(key,scene)
    save_video(scene,ROOT/(key+'-review'))
    print(key,raw,result['counts'])
    return dict(raw=raw,clip=scene['source']['sha256'],model=scene['revision'],
                sam=scene['sam_revision'],**result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fresh',action='store_true',help='Download missing inputs and run both models')
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    report={key:run(key,case,args.fresh) for key,case in CASES.items()}
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
