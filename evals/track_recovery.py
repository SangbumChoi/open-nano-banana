"""Optional one-sample recovery using round-trip flow and a new SAM 3 prediction."""
import base64

import cv2
import numpy as np

from evals.track_masks import predict, select_mask, encode, track_counts


def follow(item,src,dst):
    x,y,w,h=item['box']
    a,b=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in (src,dst)]
    roi=np.zeros_like(a)
    roi[y:y+h,x:x+w]=cv2.imdecode(np.frombuffer(base64.b64decode(item['mask']),np.uint8),0)
    points=cv2.goodFeaturesToTrack(a,80,.005,4,mask=roi)
    if points is None:return
    moved,status,_=cv2.calcOpticalFlowPyrLK(a,b,points,None)
    back,ok,_=cv2.calcOpticalFlowPyrLK(b,a,moved,None)
    good=(status & ok).ravel().astype(bool) & (np.linalg.norm(back-points,axis=2).ravel()<1.5)
    p=moved[good,0]
    p=p[(p[:,0]>=0)&(p[:,0]<a.shape[1])&(p[:,1]>=0)&(p[:,1]<a.shape[0])]
    if len(p)<6:
        return None
    center=np.median(p,axis=0)
    if np.linalg.norm(center-np.array(item['point']))>max(w,h):
        return None
    point=np.rint(center).astype(int)
    if point[0]>=a.shape[1] or point[1]>=a.shape[0]:
        return None
    return point.tolist()


def recover(scene,processor,model):
    """Keep original observations and mark all recovered IDs explicitly."""
    def rgb(frame):
        data=np.frombuffer(base64.b64decode(frame['image']),np.uint8)
        return cv2.cvtColor(cv2.imdecode(data,1),cv2.COLOR_BGR2RGB)

    for prev,cur in zip(scene['frames'],scene['frames'][1:]):
        for old in prev['items']:
            if 'mask' not in old or old.get('recovered'):
                continue
            if any(i['id']==old['id'] for i in cur['items']):
                continue
            image=rgb(cur)
            point=follow(old,rgb(prev),image)
            others=[i['point'] for i in cur['items']]
            if point is None or point in others:
                continue
            masks,scores=predict(processor,model,image,[point]+others)
            candidate=select_mask(masks[0],scores[0],point,old['area'])
            if not candidate:
                continue
            _,mask,score=candidate
            area=int(mask.sum())
            if score<.65 or not .25*old['area']<=area<=3*old['area']:
                continue
            if any(mask[y,x] for x,y in others):
                continue
            x,y,w,h=cv2.boundingRect(mask.astype('uint8'))
            tile=mask[y:y+h,x:x+w].astype('uint8')*255
            cur['items'].append(dict(id=old['id'],point=point,box=[x,y,w,h],mask=encode(tile),
                                     score=round(score,4),area=area,recovered='flow+sam3'))
    scene['counts']=track_counts(scene['frames'])
    return scene
