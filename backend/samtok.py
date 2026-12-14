"""Opt-in SAMTok-v2 profile: one generative VLM plus the released region codec.

No SAM3/Qwen fallback and no invented detection confidence. Depth remains DA3.
The official model is locally converted to MLX 4bit on Apple Silicon.
"""
from dataclasses import replace
import base64
import io
import json
import os
from pathlib import Path
import re
import time
from PIL import Image

from .config import runtime_device
from .mlx_bridge import MLXVLM
from .planning import target_phrase

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'MSALabPKU/SAMTok-v2-4B'
CODEC_ID = 'MSALabPKU/SAMTok-v2-Tokenizer'
MODEL_REVISION = 'a146e5048bfab4f652bbd82a6ae3d540b0ae8d94'
CODEC_REVISION = 'a6f287d3935b603ee5c23ddb84be039dd8225598'
MLX_PATH = Path(os.getenv('SAMTOK_MLX_PATH', str(ROOT / 'models/SAMTok-v2-4B-4bit')))
_loaded = {}


def profile_info():
    try:
        meta=json.loads((MLX_PATH/'conversion.json').read_text())
        available=(meta.get('source')==MODEL_ID and meta.get('revision')==MODEL_REVISION
                   and meta.get('codec')==CODEC_ID and meta.get('codec_revision')==CODEC_REVISION
                   and meta.get('region_tokens_preserved')==4098 and any(MLX_PATH.glob('*.safetensors')))
    except (OSError,ValueError,TypeError):
        meta={}; available=False
    return {'id':'samtok', 'model':MODEL_ID, 'runtime_checkpoint':str(MLX_PATH),
            'quantization':'4bit affine / group size 64', 'codec':CODEC_ID,
            'image_long_side':{'segmentation':1024,'answer':640,'ocr':1280},
            'available':available, 'revision':MODEL_REVISION, 'codec_revision':CODEC_REVISION,
            'loaded_models':['samtok_'+key for key in _loaded],
            'generation_metrics':_loaded['vlm'].last_metrics if 'vlm' in _loaded else {}}


def with_profile(nodes):
    return [replace(node, model=MODEL_ID + (' + ' + CODEC_ID if node.task=='regions' else ''))
            if node.task!='depth' else node for node in nodes]


def vlm():
    if 'vlm' not in _loaded:
        if not profile_info()['available']:
            raise RuntimeError('SAMTok 4B MLX weights are not ready. Run scripts/setup_samtok.sh first.')
        _loaded['vlm'] = MLXVLM(str(MLX_PATH))
    return _loaded['vlm']


def codec():
    if 'codec' not in _loaded:
        from modeling.tokenizer import RegionTokenizer
        from huggingface_hub import snapshot_download
        path=snapshot_download(CODEC_ID,revision=CODEC_REVISION,allow_patterns=['config.json','model.safetensors'])
        _loaded['codec'] = RegionTokenizer.load(path).to(runtime_device()).eval()
    return _loaded['codec']


def answer(image, prompt, *, preserve_tokens=False, max_tokens=256, side=None):
    side = side or (1024 if preserve_tokens else 640)
    source=image.copy()
    source.thumbnail((side,side))
    return vlm().generate(source,prompt,max_tokens=max_tokens,preserve_special_tokens=preserve_tokens,
                          enable_thinking=preserve_tokens)


def valid_region_count(raw):
    # Validate the actual generated vocabulary, before allowing upstream decode.
    body=raw.split('<|im_end|>')[0].rsplit('</think>',1)[-1]
    spans=re.findall(r'<\|mt_start\|>((?:<\|mt_\d{4}\|>)*)<\|mt_end\|>',body)
    for span in spans:
        codes=[int(x) for x in re.findall(r'<\|mt_(\d{4})\|>',span)]
        if len(codes)!=2 or not (0<=codes[0]<2048 and 2048<=codes[1]<4096):
            raise ValueError('SAMTok generated invalid residual region codes')
    if '<|mt_' in body and (not spans or len(spans)!=body.count('<|mt_start|>') or len(spans)!=body.count('<|mt_end|>') or len(re.findall(r'<\|mt_\d{4}\|>',body))!=2*len(spans)):
        raise ValueError('SAMTok generated incomplete region tokens')
    if not spans and not re.search(r'\b(none|no matching|no objects|no such object|no such instance|not found)\b',body,re.I):
        raise ValueError('SAMTok returned text instead of region tokens: '+body[:160])
    if len(spans)>30:
        raise ValueError('SAMTok returned more than 30 regions')
    return len(spans)


def regions(image, query, upstream):
    from modeling.tokenizer import decode_masks
    concept=upstream.get('concept') or target_phrase(query) or query.strip()
    # Keep referring expressions intact; do not collapse "cat on the left" to
    # a bag of target keywords. Spatial plans need all candidate instances.
    expression=re.sub(r'^\s*(segment|mask|isolate)\s+', '', query, flags=re.I).strip().rstrip('.')
    is_segment=bool(re.match(r'^\s*(segment|mask|isolate)\b',query,re.I))
    if is_segment and not re.search(r'\b(all|each|every)\b',expression,re.I) and not upstream.get('concept'):
        prompt=f'Segment one COCO instance: {expression}'
        concept=expression
    else:
        prompt=f'Segment all matching COCO instances, or say none: {concept}'
    started=time.perf_counter()
    raw=answer(image,prompt,preserve_tokens=True,max_tokens=1024)
    count=valid_region_count(raw)
    if not count:
        return []
    masks=decode_masks(codec(),image,raw)
    if len(masks)!=count:
        raise ValueError('Decoded mask count does not match generated region codes')
    rows=[]
    for mask in masks:
        png=Image.fromarray(mask.astype('uint8')*255,mode='L')
        box=png.getbbox()
        if box is None:
            raise ValueError('SAMTok generated an empty mask')
        buf=io.BytesIO();png.save(buf,format='PNG')
        rows.append({'label':concept,'score':None,'box':list(map(float,box)),
                     'size':list(image.size),'mask_png_base64':base64.b64encode(buf.getvalue()).decode('ascii'),
                     'model':MODEL_ID,'codec':CODEC_ID,'raw_generation':raw,
                     'generation_metrics':vlm().last_metrics,
                     'elapsed_seconds':round(time.perf_counter()-started,3)})
    return rows


def caption(image, query, upstream):
    return {'answer':answer(image,query or 'Describe the image concisely.')}


def ocr(image, query, upstream):
    source=image
    boxes=upstream.get('regions_1',[])
    from .grounding import scoped_text_target
    target=scoped_text_target(query, target_phrase(query))
    if boxes and target:
        source=image.crop(tuple(round(v) for v in boxes[0]['box']))
    side=1280
    scale=side/max(source.size)
    if scale>1:
        source=source.resize((round(source.width*scale),round(source.height*scale)),Image.Resampling.LANCZOS)
    prompt='Transcribe all clearly visible text in the image. Preserve every word and original spelling. Return only the transcription.'
    return {'text':answer(source,prompt,side=side),'region':target}


def synthesis(image, query, upstream):
    candidates=[{'instance':r['instance_index']+1,'label':r['label'],
                 'relative_depth':round(r['mean_relative_depth'],4)}
                for r in upstream.get('depth_1',{}).get('region_depths',[])]
    prompt=(f'{query}\nFallible region evidence: {candidates}. '
            'Lower relative depth is nearer; values are not meters. If evidence is ambiguous, say so.')
    return {'answer':answer(image,prompt),'candidates':candidates}


def adapters(depth_adapter):
    from .grounding import localize
    def plan_regions(image, query, upstream):
        return localize(image, query, upstream, answer, regions)
    return {'regions':plan_regions,'caption':caption,'ocr':ocr,'synthesis':synthesis,'depth':depth_adapter}
