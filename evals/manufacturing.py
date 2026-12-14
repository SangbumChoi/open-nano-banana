"""Dense cap inspection. Run after evals.compare --case manufacturing-line."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from backend.runtime import _call_regions, _png_data
from backend.studio import fill, tile
from backend.vision_tools import decode

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'comparisons/manufacturing'
CACHE=ROOT/'outputs/manufacturing'


def collect(image):
    # Overlap both sides of each internal divider so caps on a seam stay whole.
    w,h=image.size
    result=[]
    for i in range(3):
        left=max(0,i*w//3-w//20)
        right=min(w,(i+1)*w//3+w//20)
        crop=(left,0,right,h)
        source=image.crop(crop)
        rows=_call_regions(source,'green dropper cap',{'concept':'green dropper cap'})
        print(i,len(rows),flush=True)
        result.append(dict(crop=crop,rows=rows))
    (CACHE/'tiles.json').write_text(json.dumps(result))


def select(image, groups):
    """Assign shared pixels to the highest confidence instance first."""
    w,h=image.size
    green=cv2.inRange(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2HSV),(38,65,35),(88,255,255))
    taken=np.zeros((h,w),bool)
    instances=[]
    candidates=sorted(((r['score'],g['crop'],r) for g in groups for r in g['rows']),
                      key=lambda item:-item[0])
    for score,(x,y,right,bottom),row in candidates:
        if score<.5:
            break
        mask=decode(row['mask_png_base64']).resize((right-x,bottom-y),Image.Resampling.NEAREST)
        box=mask.getbbox()
        if not box or (x and box[0]==0) or (right<w and box[2]==right-x):
            continue
        a,b,c,d=box
        region=np.s_[y+b:y+d,x+a:x+c]
        pixels=np.asarray(mask.crop(box))>127
        if np.count_nonzero(pixels & (green[region]>0)) < .5*pixels.sum():
            continue
        # Reject repeat proposals even if a noisy edge extends past the first.
        if np.count_nonzero(taken[region]&pixels)>.35*pixels.sum():
            continue
        pixels &= (green[region]>0) & ~taken[region]
        n,labels,stats,_=cv2.connectedComponentsWithStats(pixels.astype('uint8'))
        if n<2:
            continue
        pixels=labels==(1+stats[1:,4].argmax())
        if pixels.sum()<40:
            continue
        taken[region]|=pixels
        tile_mask=Image.fromarray(pixels.astype('uint8')*255)
        instances.append((score,(x+a,y+b),tile_mask))
    return instances,Image.fromarray(taken.astype('uint8')*255)


def inspect_row(instances):
    # Independent visual references on the unobstructed straight stretch.
    result=[]
    for x in [1290,1352,1414,1478,1543,1608]:
        ids=[i+1 for i,(_, (left,top),mask) in enumerate(instances)
             if left<=x<left+mask.width and top<=350<top+mask.height and mask.getpixel((x-left,350-top))]
        result.append(ids[0] if ids else None)
    return result


def run(image):
    trace=json.loads((ROOT/'comparisons/manufacturing-line.json').read_text())
    raw=[r for s in trace['steps'] if s.get('accepted') and s['task'].startswith('segment ') for r in s['output']]
    whole=[dict(crop=[0,0,*image.size],rows=raw)]
    tiles=json.loads((CACHE/'tiles.json').read_text())
    report={'raw_proposals':len(raw)}
    for name,groups in [('whole',whole),('combined',whole+tiles)]:
        instances,union=select(image,groups)
        report[name]=dict(count=len(instances),row_ids=inspect_row(instances))
        print(name,report[name],flush=True)
    layers=[]
    source=image.convert('RGBA')
    for i,(score,offset,mask) in enumerate(instances,1):
        full=Image.new('L',image.size)
        full.paste(mask,offset)
        layers.append(tile(source,full,f'Green cap {i}','object',score=score))
    layers.append(dict(kind='background',name='Background',box=[0,0,*image.size],png=_png_data(fill(source,union))))
    path=CACHE/'scene.json'
    path.write_text(json.dumps(dict(width=image.width,height=image.height,layers=layers)))
    ids=report['combined']['row_ids']
    idx=(ids[3] or next(i for i in ids if i))-1
    subprocess.run(['node',str(ROOT/'evals/dci/render.mjs'),str(path),str(OUT),str(idx)],check=True)
    def load(name):
        return np.array(Image.open(OUT/(name+'.png')).convert('RGB'))
    base=load('base')
    selected=np.zeros(base.shape[:2],bool)
    _,(x,y),mask=instances[idx]
    selected[y:y+mask.height,x:x+mask.width]=np.asarray(mask)>0
    report['selected']=idx+1
    overlay=[]
    for i,layer in enumerate(layers[:-1],1):
        a,b,c,d=layer['box']
        color='#ffe760' if i in ids else '#94efff'
        overlay.append(f'<g><title>Cap {i} · score {layer["score"]:.2f}</title>'
                       f'<rect x="{a}" y="{b}" width="{c-a}" height="{d-b}" fill="none" stroke="{color}"/>'
                       f'<text x="{(a+c)/2}" y="{(b+d)/2+3}" fill="{color}" font-size="{min(13,(c-a)*.45)}">{i}</text></g>')
    svg=(OUT/'layers.svg').read_text()
    (OUT/'inspection.svg').write_text(svg.replace('</svg>',
        '<g text-anchor="middle" font-family="Arial" font-weight="bold" stroke="#122128" stroke-width="2" paint-order="stroke">'+''.join(overlay)+'</g></svg>'))
    report['checks']=checks=dict(original=np.array_equal(base,np.asarray(image)),reset=np.array_equal(base,load('reset')))
    checks['distinct_row_caps']=None not in ids and len(set(ids))==len(ids)
    for effect,dx,dy in [('tint',0,0),('hide',0,0),('blur',0,0),('left',-12,0),('right',12,0),('down',0,9)]:
        changed=(load(effect)!=base).any(axis=2)
        shift=np.float32([[1,0,dx],[0,1,dy]])
        allowed=selected|(cv2.warpAffine(selected.astype('uint8'),shift,image.size)>0)
        checks[effect]=bool(changed.any() and not changed[~allowed].any())
    report['instances']=[dict(id=i+1,box=l['box'],score=l['score']) for i,l in enumerate(layers[:-1])]
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(checks)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    args=parser.parse_args()
    image=ImageOps.exif_transpose(Image.open(ROOT/'evals/domain_images/Manufacturing_Line.jpg')).convert('RGB')
    if args.collect:
        collect(image)
    run(image)
