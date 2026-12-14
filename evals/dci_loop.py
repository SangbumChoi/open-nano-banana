"""Replay candidate effects from immutable model outputs. See evals/dci/README.md."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from backend.refinement import extend, texture
from backend.studio import decompose
from backend.runtime import _png_data
from evals.dci_collect import CACHE, ROOT, cases, key
from evals.dci_grid import EXPECTED, fixture

OUT = ROOT/'comparisons/dci'
SVG = '{http://www.w3.org/2000/svg}'


def masks(scene):
    for i,layer in enumerate(scene['layers']):
        if layer['kind'] not in ('object','text') or (layer['kind']=='text' and 'grid' not in layer):
            continue
        tile = Image.open(io.BytesIO(base64.b64decode(layer['png'])))
        x,y,r,b = layer['box']
        mask = np.zeros((scene['height'],scene['width']),np.uint8)
        mask[y:b,x:r]=np.asarray(tile.getchannel('A'))
        yield i,mask


def rings(image):
    # Inspection baseline. Only valid for high contrast, separated annuli.
    gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
    _,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    contours,hierarchy=cv2.findContours(binary,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    result=[]
    for i,c in enumerate(contours):
        child=hierarchy[0,i,2]
        area=cv2.contourArea(c)
        if child<0 or area<100 or 4*np.pi*area/cv2.arcLength(c,True)**2<.75:
            continue
        if not .06<cv2.contourArea(contours[child])/area<.55:
            continue
        x,y,w,h=cv2.boundingRect(c)
        result.append([x,y,x+w,y+h])
    return result


def inventory(scene,image,centers):
    predicted=[mask>0 for _,mask in masks(scene)]
    yy,xx=np.indices((image.height,image.width))
    matches=[]
    for x,y in centers:
        d=(xx-x)**2+(yy-y)**2
        truth=(d<=56**2)&(d>22**2)
        scores=[(np.count_nonzero(truth&m)/np.count_nonzero(truth|m),i)
                for i,m in enumerate(predicted)]
        iou,index=max(scores,default=(0,None))
        matches.append((round(iou,3),index))
    return dict(expected=len(centers),predicted=len(predicted),geometry_count=len(rings(image)),
                best_mask_iou=[s for s,_ in matches],
                one_to_one=len(predicted)==len(centers)==len({i for s,i in matches if s>=.75}),
                false_text=[r['text'] for r in scene['layers'] if r['kind']=='text'])


def background(image):
    rgb=np.asarray(image)
    h,w=rgb.shape[:2]
    p=max(1,min(w,h)//20)
    hold=np.zeros((h,w),np.uint8)
    hold[h//2-p:h//2+p,w//2-p:w//2+p]=255
    damaged=rgb.copy()
    damaged[hold>0]=0
    def error(a,b,mask):
        return round(float(np.abs(a[mask].astype(float)-b[mask]).mean()),3)
    metrics={}
    for name,result in [('telea',cv2.inpaint(damaged,hold,3,cv2.INPAINT_TELEA)),
                        ('texture',texture(damaged,hold))]:
        metrics['inpaint_'+name]=error(result,rgb,hold>0)
    crop=image.crop((p,p,w-p,h-p))
    border=np.ones((h,w),bool)
    border[p:-p,p:-p]=False
    for name in ['replicate','reflect','texture']:
        result=np.asarray(extend(crop,p,name))
        assert np.array_equal(result[~border],rgb[~border])
        metrics['outpaint_'+name]=error(result,rgb,border)
    return metrics


def motion(base,changed,mask,dx,dy):
    h,w=mask.shape
    original=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)
    moved=cv2.cvtColor(changed,cv2.COLOR_RGB2GRAY)
    points=cv2.goodFeaturesToTrack(original,80,.015,5,mask=mask)
    affine=np.float32([[1,0,dx],[0,1,dy]])
    dest=cv2.warpAffine(mask,affine,(w,h))
    allowed=(dest>0)|(mask>0)
    diff=(base!=changed).any(axis=2)
    result=dict(dx=dx,dy=dy,changed=int(diff.sum()),outside=int(diff[~allowed].sum()),
                corners=0,tracked=0,median_error_px=None)
    if points is not None:
        next_pts,status,_=cv2.calcOpticalFlowPyrLK(original,moved,points,None)
        err=np.linalg.norm(next_pts[:,0]-points[:,0]-[dx,dy],axis=1)[status.ravel()>0]
        result.update(corners=len(points),tracked=len(err),
                      median_error_px=round(float(np.median(err)),2) if len(err) else None)
    return result


def replay(path,folder,image,centers,grid=False):
    scene=json.loads(path.read_text())
    objects=list(masks(scene))
    folder.mkdir(parents=True,exist_ok=True)
    # Prefer an isolated subject to a full-frame region.
    def priority(item):
        pixels=np.count_nonzero(item[1])
        return (pixels<.60*item[1].size,pixels)
    candidates=objects
    if not candidates and not grid:
        # Retain the failed discovery score, but still exercise editing on a
        # known, clearly identified crop when a profile found no subjects.
        w,h=image.size
        patch=Image.new('L',image.size)
        patch.paste(255,(w//4,h//4,3*w//4,3*h//4))
        probe=decompose(image,[dict(label='Central test crop',mask_png_base64=_png_data(patch))],[])
        scene.update(probe)
        path=folder/'probe.json'
        path.write_text(json.dumps(scene))
        candidates=list(masks(scene))
    idx,mask=max(candidates,key=priority,default=(-1,None))
    subprocess.run(['node',str(ROOT/'evals/dci/render.mjs'),str(path),str(folder),str(idx)],check=True,timeout=100)
    def load(name):
        return np.array(Image.open(folder/(name+'.png')).convert('RGB'))
    base=load('base')
    svg=ET.parse(folder/'layers.svg').getroot()
    groups=svg.findall(SVG+'g')
    checks=dict(exact_base=np.array_equal(base,np.asarray(image)),layer_count=len(groups)==len(scene['layers']))
    details=dict(profile=scene['profile'],warnings=scene['warnings'],checks=checks,instances=len(objects))
    if not grid:
        checks['has_object']=bool(objects)
    if grid:
        cells={}
        for group in groups:
            text=group.find('.//'+SVG+'text')
            if text is None:
                continue
            cell=group.get('data-grid-id')
            assert cell not in cells
            cells[cell]=text.text
            root=ET.parse(folder/(cell+'-1.svg')).getroot()
            checks['isolated_'+cell]=(len(root)==1 and root.attrib==svg.attrib
                and ET.tostring(root[0])==ET.tostring(group))
        details['labels']=cells
        details['raw_labels']={l['grid']['id']:l['grid'].get('raw',l['text'])
                               for l in scene['layers'] if l.get('grid')}
        checks['cell_text']=cells=={c['id']:v for c,v in zip(scene['cells'],EXPECTED) if v}
        checks['cell_positions']=all(l['grid']['bounds'][0]<=l['box'][0]<l['box'][2]<=l['grid']['bounds'][2]
          and l['grid']['bounds'][1]<=l['box'][1]<l['box'][3]<=l['grid']['bounds'][3] for l in scene['layers'][:-1])
    if centers:
        details['inspection']=inventory(scene if objects else {'layers':[]},image,centers)
    if idx<0:
        checks['has_object']=False
        return details
    details['target']=scene['layers'][idx]['name']
    details['boxes']=[scene['layers'][i]['box'] for i,_ in objects]
    bbox=cv2.boundingRect(mask)
    x,y,w,h=bbox
    details['bbox']=[x,y,x+w,y+h]
    checks['tight_box']=details['bbox']==scene['layers'][idx]['box']
    checks['reset']=np.array_equal(base,load('reset'))
    for effect in ('tint','blur','hide'):
        diff=(base!=load(effect)).any(axis=2)
        details[effect]=dict(inside=int(diff[mask>0].sum()),outside=int(diff[mask==0].sum()))
        checks[effect]=bool(diff.any() and not diff[mask==0].any())
    details['moves']=[motion(base,load(n),mask,dx,dy) for n,dx,dy in [('right',12,0),('left',-12,0),('down',0,9)]]
    checks['moves']=all(m['changed'] and not m['outside'] for m in details['moves'])
    return details


def cached_replay(path, dest, image, centers, grid, reuse):
    # Reuse only unchanged inputs, renderer and scoring code.
    digest = hashlib.sha256()
    for f in [path, Path(__file__), ROOT/'evals/dci/render.mjs', ROOT/'frontend/studio/scene.js',
              ROOT/'evals/dci/package-lock.json', ROOT/'evals/dci_grid.py', ROOT/'evals/dci_collect.py']:
        digest.update(f.read_bytes())
    cache = CACHE/(path.stem+'.metrics')
    if reuse and cache.exists() and (dest/'layers.svg').exists():
        saved = json.loads(cache.read_text())
        if saved['key']==digest.hexdigest():
            return saved['result']
    result = replay(path,dest,image,centers,grid)
    cache.write_text(json.dumps(dict(key=digest.hexdigest(),result=result)))
    return result


def evaluate(reuse=False):
    OUT.mkdir(exist_ok=True,parents=True)
    report={}
    missing=[]
    for name,image,centers in [*cases(),('grid',fixture(),[])]:
        entry={}
        for profile in ('samtok','compact'):
            path=CACHE/f'grid-{profile}.json' if name=='grid' else key(name,image,profile)
            if not path.exists():
                missing.append(path.name)
                continue
            dest=(OUT if name=='grid' else CACHE/'renders')/name/profile
            try:
                result=cached_replay(path,dest,image,centers,name=='grid',reuse)
                entry[profile]=result
                print(name,profile,[k for k,v in result['checks'].items() if not v],flush=True)
            except Exception as exc:
                entry[profile]={'error':str(exc)}
                print(name,profile,exc,flush=True)
        if entry:
            entry['mae']=background(image)
            report[name]=entry
    (OUT/'report.json').write_text(json.dumps(dict(results=report,missing=missing),indent=2,ensure_ascii=False)+'\n')
    return report,missing


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--strict',action='store_true')
    parser.add_argument('--reuse',action='store_true')
    args=parser.parse_args()
    results,missing=evaluate(args.reuse)
    print('Missing:',len(missing))
    if args.strict and (missing or any('error' in r or not all(r['checks'].values())
            or not r.get('inspection',{}).get('one_to_one',True)
            for entry in results.values() for k,r in entry.items() if k!='mae')):
        raise SystemExit(1)
