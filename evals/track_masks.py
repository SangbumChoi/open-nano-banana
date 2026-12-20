"""Apply SAM 3 to Molmo3 video tracks. Missing observations stay missing."""
import base64
import json
import math

import cv2
import numpy as np
from PIL import Image

from evals.tracking import DEST, WINDOWS, frames

SAM = 'facebook/sam3'
SAM_REV = '3c879f39826c281e95690f02c7821c4de09afae7'


def encode(array,extension='.png'):
    ok,data = cv2.imencode(extension,array)
    if not ok:
        raise ValueError('Frame encoding failed')
    return base64.b64encode(data).decode()


def select_mask(options,scores,xy,previous_area):
    x,y = xy
    best = None
    for mask,confidence in zip(options,scores,strict=True):
        if not mask[y,x]:
            continue
        _,labels = cv2.connectedComponents(mask.astype('uint8'))
        component = labels==labels[y,x]
        area = int(component.sum())
        if not 12<=area<mask.size*.42:
            continue
        score = float(confidence)-(.09*abs(math.log(area/previous_area)) if previous_area else 0)
        if best is None or score>best[0]:
            best = score,component,float(confidence)
    return best


def predict(processor,model,image,points):
    import torch
    unique = list(dict.fromkeys(map(tuple,points)))
    prompts = [[pt]+[list(other) for other in unique if other!=tuple(pt)] for pt in points]
    labels = [[1]+[0]*(len(row)-1) for row in prompts]
    inputs = processor(images=Image.fromarray(image),input_points=[prompts],input_labels=[labels],
                       return_tensors='pt').to(model.device)
    with torch.inference_mode():
        result = model(**inputs,multimask_output=True)
    masks = processor.post_process_masks(result.pred_masks.cpu(),inputs['original_sizes'].cpu())[0]
    return masks.numpy(),result.iou_scores[0].cpu().numpy()


def build(name,processor,model):
    raw = json.loads((DEST/(name+'.json')).read_text())
    indices,video = frames(raw['source'])
    if indices!=raw['indices'] or set(raw['tracks'])!=set(WINDOWS[name][2]):
        raise ValueError('Incomplete video grounding')
    result = segment(raw,video,WINDOWS[name][2],processor,model)
    path = DEST/(name+'.studio.json')
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,separators=(',',':')))
    tmp.replace(path)


def track_counts(frames):
    """IDs are scoped to one prompt and clip. Missing detections stay absent."""
    sets = [{item['id'] for item in frame['items']} for frame in frames]
    return dict(per_frame=[len(ids) for ids in sets], unique_ids=len(set().union(*sets)))


def segment(raw,video,targets,processor,model):
    indices = raw['indices']
    name = raw['source']['id']
    rate = raw['rate']
    h,w = video.shape[1:3]
    groups = [{} for _ in indices]
    for key,track in raw['tracks'].items():
        for row in track:
            n = round(row['time']*rate)
            if not 0<=n<len(indices) or abs(n-row['time']*rate)>.1:
                raise ValueError('Invalid track time')
            x,y = map(round,row['xy'])
            if 0<=x<w and 0<=y<h:
                identity = key+'-'+str(row['object_id'])
                if identity in groups[n]:
                    raise ValueError('Duplicate tracking observation')
                groups[n][identity] = [x,y]
    previous = {}
    output = []
    for i,(image,group) in enumerate(zip(video,groups,strict=True)):
        items = []
        if group:
            masks,scores = predict(processor,model,image,list(group.values()))
            for j,(key,point) in enumerate(group.items()):
                item = dict(id=key,point=point)
                chosen = select_mask(masks[j],scores[j],point,previous.get(key))
                if chosen:
                    _,mask,score = chosen
                    previous[key] = int(mask.sum())
                    x,y,bw,bh = cv2.boundingRect(mask.astype('uint8'))
                    tile = mask[y:y+bh,x:x+bw].astype('uint8')*255
                    item.update(box=[x,y,bw,bh],mask=encode(tile),score=round(score,4),area=previous[key])
                items.append(item)
        output.append(dict(index=indices[i],time=indices[i]/raw['source']['fps'],
                           image=encode(image[:,:,::-1],'.jpg'),items=items))
        print(name,i,[(r['id'],r.get('box')) for r in items],flush=True)
    return dict(source=raw['source'],model=raw['model'],revision=raw['revision'],sam=SAM,
                  sam_revision=SAM_REV,width=w,height=h,rate=rate,counts=track_counts(output),frames=output,targets=targets)


def load_sam():
    import torch
    from transformers import Sam3TrackerModel,Sam3TrackerProcessor
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    processor = Sam3TrackerProcessor.from_pretrained(SAM,revision=SAM_REV)
    model = Sam3TrackerModel.from_pretrained(SAM,revision=SAM_REV).eval().to(device)
    return processor,model


def main():
    processor,model = load_sam()
    for name in WINDOWS:
        build(name,processor,model)


if __name__=='__main__':
    main()
