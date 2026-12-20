"""Ground short, reproducible video windows with native Molmo3 track tokens."""
import json
import cv2
import numpy as np
from evals.references import OUT,CASES,MODEL,REVISION,load_model,digest

DEST = OUT.parent/'tracking'
WINDOWS = {
    'pick':(6,2,{'pot':'the blue pot','gripper':'the robot gripper'}),
    'top':(16,1,{'right':'the robot gripper on the right','bowl':'the bowl in the middle'}),
    'matcha':(4,2,{'left':'the left gripper finger','right':'the right gripper finger'}),
}


def frames(case):
    seconds,rate,_ = WINDOWS[case['id']]
    file = OUT/case['local']
    if digest(file)!=case['sha256']:
        raise ValueError('Unexpected input')
    video = cv2.VideoCapture(str(file))
    indices = [round(i*case['fps']/rate) for i in range(seconds*rate+1)]
    data = []
    try:
        for i in indices:
            video.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,frame = video.read()
            if not ok or round(video.get(cv2.CAP_PROP_POS_FRAMES))!=i+1:
                raise ValueError(f'Cannot read frame {i}')
            data.append(frame[:,:,::-1].copy())
    finally:
        video.release()
    return indices,np.stack(data)


def ground(processor,model,video,rate,prompt):
    import torch
    from transformers.video_utils import VideoMetadata
    meta = VideoMetadata(total_num_frames=len(video),fps=rate,height=video.shape[1],width=video.shape[2],
                         frames_indices=list(range(len(video))))
    chat = [dict(role='user',content=[dict(type='video'),dict(type='text',text=prompt)])]
    text = processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
    inputs = processor(text=text,videos=[video],video_metadata=[meta],do_sample_frames=False,
                       return_metadata=True,return_tensors='pt')
    metadata = inputs.pop('video_metadata')
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs,max_new_tokens=256,do_sample=False,return_dict_in_generate=True)
    ids = out.sequences[:,inputs['input_ids'].shape[1]:]
    elements = processor.post_process_grounding(ids,out.grounding,inputs,
        target_sizes=[[(video.shape[1],video.shape[2])]],video_metadata=metadata)[0]
    tracks = []
    for el in elements:
        if el['type']=='video_tracks':
            for t,xy,obj in zip(el['timestamps'],el['points'],el['object_ids'],strict=True):
                tracks.append(dict(time=float(t),xy=xy.tolist(),object_id=int(obj)))
    print(prompt,len(tracks),'observations',flush=True)
    if not tracks:
        raise RuntimeError('Molmo3 produced no tracks for '+prompt)
    return tracks


def run():
    processor,model = load_model(raw=True)
    DEST.mkdir(exist_ok=True)
    for case in CASES:
        name = case['id']
        if name not in WINDOWS:
            continue
        _,rate,targets = WINDOWS[name]
        indices,video = frames(case)
        result = dict(source=case,indices=indices,rate=rate,model=MODEL,revision=REVISION,tracks={})
        for key,label in targets.items():
            result['tracks'][key] = ground(processor,model,video,rate,'Track '+label+'.')
            (DEST/(name+'.json')).write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    run()
