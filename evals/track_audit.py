"""Check identities, mask support and visible motion. No labels enter inference."""
import base64
import json
import math

import numpy as np
import cv2
from evals.tracking import DEST,WINDOWS


def audit(name,data):
    frames = data['frames']
    seconds,rate,targets = WINDOWS[name]
    assert len(frames)==seconds*rate+1
    tracks = {}
    for n,frame in enumerate(frames):
        assert frame['index']==round(n*data['source']['fps']/rate)
        assert abs(frame['time']-frame['index']/data['source']['fps'])<.001
        assert len(frame['items'])==len(targets)
        for item in frame['items']:
            key = item['id'].split('-')[0]
            history = tracks.setdefault(key,dict(id=item['id'],points=[],masks=0))
            assert item['id']==history['id']
            px,py = item['point']
            assert 0<=px<data['width'] and 0<=py<data['height']
            history['points'].append((px,py))
            if 'mask' in item:
                x,y,w,h = item['box']
                assert 0<=x<=px<x+w<=data['width'] and 0<=y<=py<y+h<=data['height']
                mask = cv2.imdecode(np.frombuffer(base64.b64decode(item['mask']),np.uint8),0)
                assert mask.shape==(h,w) and mask[py-y,px-x]
                assert int(np.count_nonzero(mask))==item['area']
                assert cv2.boundingRect(mask)==(0,0,w,h)
                history['masks']+=1
    assert set(tracks)==set(targets)
    for history in tracks.values():
        points = history['points']
        assert len(points)==len(frames)
        assert history['masks']>=.85*len(frames)
        history['travel_px']=round(sum(math.dist(a,b) for a,b in zip(points,points[1:])),2)
        history['delta_px']=[b-a for a,b in zip(points[0],points[-1])]
    if name=='pick':
        assert tracks['pot']['delta_px'][0]>.3*data['width']
        assert tracks['gripper']['delta_px'][0]>.3*data['width']
        assert all(p[1]>g[1] for p,g in zip(tracks['pot']['points'],tracks['gripper']['points']))
    elif name=='top':
        a,b = tracks['right']['points'],tracks['bowl']['points']
        assert math.dist(a[-1],b[-1])<.7*math.dist(a[0],b[0])
        assert max(math.dist(b[0],p) for p in b)<data['width']*.1
    else:
        assert all(a[0]<b[0] for a,b in zip(tracks['left']['points'],tracks['right']['points']))
    return tracks


def main():
    report = {}
    for name in WINDOWS:
        scene=json.loads((DEST/(name+'.studio.json')).read_text())
        report[name]=dict(source=scene['source'],model=scene['model'],revision=scene['revision'],
                          sam=scene['sam'],sam_revision=scene['sam_revision'],
                          tracks=audit(name,scene))
        print(name,[(k,r['masks'],r['delta_px']) for k,r in report[name]['tracks'].items()])
    (DEST/'audit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
