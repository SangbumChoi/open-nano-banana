"""Real released codec probe, independent of generated VLM region tokens."""
import base64
import io
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'comparisons/samtok'


def main():
    deadline=time.monotonic()+1800
    while True:
        try:
            hf_hub_download('MSALabPKU/SAMTok-v2-Tokenizer','model.safetensors',local_files_only=True)
            break
        except Exception:
            if time.monotonic()>deadline: raise
            time.sleep(5)
    import torch
    from backend.config import runtime_device
    from modeling.tokenizer import RegionTokenizer,encode_regions,decode_masks
    torch.set_num_threads(4)
    start=time.monotonic()
    codec=RegionTokenizer.load('MSALabPKU/SAMTok-v2-Tokenizer').to(runtime_device()).eval()
    report={'device':str(codec.device),'dtype':str(codec.dtype),'parameters':sum(p.numel() for p in codec.parameters()),
            'load_seconds':round(time.monotonic()-start,3)}
    cats=Image.open(ROOT/'evals/fixtures/cats.png').convert('RGB')
    start=time.monotonic()
    code=encode_regions(codec,cats,boxes=[[14,57,316,474]])[0]
    masks=decode_masks(codec,cats,code)
    report['box_prompt']={'tokens':code,'shape':list(masks.shape),'area':int(masks.sum()),
        'left_hit':bool(masks[0,200,100]),'right_hit':bool(masks[0,220,450]),'seconds':round(time.monotonic()-start,3)}
    assert masks.shape==(1,cats.height,cats.width)
    assert masks.any(),'Codec returned no foreground'
    Image.fromarray(masks[0].astype('uint8')*255).save(OUT/'codec-left-cat.png')
    source=Image.open(ROOT/'evals/domain_images/IMG_2744.webp').convert('RGB')
    rows=json.loads((ROOT/'comparisons/current-profile/regions.json').read_text())['outputs']['regions_1']['output']
    for row in rows:
        mask=np.array(Image.open(io.BytesIO(base64.b64decode(row['mask_png_base64']))).convert('L'))>127
        if mask[559,526]: break
    code=encode_regions(codec,source,masks=mask[None])[0]
    rebuilt=decode_masks(codec,source,code)[0]
    report['mask_reconstruction']={'tokens':code,'reference':'SAM3 predicted foreground ball mask; not ground truth',
        'iou':float((mask&rebuilt).sum()/max(1,(mask|rebuilt).sum())),
        'ball_point':bool(rebuilt[559,526]),'marker_point':bool(rebuilt[562,1240])}
    Image.fromarray(rebuilt.astype('uint8')*255).save(OUT/'codec-ball.png')
    if codec.device.type=='mps':
        report['mps_current_allocated_bytes']=torch.mps.current_allocated_memory()
        report['mps_driver_allocated_bytes']=torch.mps.driver_allocated_memory()
        report['memory_scope']='Allocator snapshots after inference, not peak memory'
    report['status']='ok'
    (OUT/'codec-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
