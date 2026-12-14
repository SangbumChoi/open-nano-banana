"""Download pinned official SAMTok artifacts, then locally convert the VLM to MLX.

Run in .venv-vlm. No model source code is executed from a Hugging Face repository.
Stop a loaded application server before conversion to leave enough GPU memory.
"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from huggingface_hub import snapshot_download

ROOT=Path(__file__).resolve().parents[1]
MODEL='MSALabPKU/SAMTok-v2-4B'
REVISION='a146e5048bfab4f652bbd82a6ae3d540b0ae8d94'
CODEC='MSALabPKU/SAMTok-v2-Tokenizer'
CODEC_REVISION='a6f287d3935b603ee5c23ddb84be039dd8225598'
DEST=ROOT/'models/SAMTok-v2-4B-4bit'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download-only',action='store_true')
    parser.add_argument('--local-only',action='store_true')
    args=parser.parse_args()
    source=snapshot_download(MODEL,revision=REVISION,local_files_only=args.local_only,
                             allow_patterns=['*.json','*.safetensors','*.jinja'],max_workers=3)
    snapshot_download(CODEC,revision=CODEC_REVISION,local_files_only=args.local_only,
                      allow_patterns=['config.json','model.safetensors'],max_workers=1)
    if args.download_only:
        print('Official VLM and codec downloaded; conversion not run.')
        return
    manifest=DEST/'conversion.json'
    if manifest.is_file():
        meta=json.loads(manifest.read_text())
        if meta.get('revision')==REVISION and any(DEST.glob('*.safetensors')):
            print('Pinned SAMTok MLX conversion already present:',DEST)
            return
    subprocess.run([sys.executable,'-m','mlx_vlm','convert','--hf-path',source,
                    '--mlx-path',str(DEST),'-q','--q-bits','4','--q-group-size','64'],check=True)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(DEST)
    tokens=['<|mt_start|>','<|mt_end|>']+[f'<|mt_{n:04d}|>' for n in range(4096)]
    ids=tokenizer.convert_tokens_to_ids(tokens)
    if len(set(ids))!=len(tokens) or tokenizer.unk_token_id in ids:
        raise ValueError('Conversion did not preserve all 4098 SAMTok region tokens')
    if not any(DEST.glob('*.safetensors')):
        raise ValueError('Conversion produced no model weights')
    meta={'source':MODEL,'revision':REVISION,'codec':CODEC,'codec_revision':CODEC_REVISION,
          'bits':4,'group_size':64,'method':'affine RTN','region_tokens_preserved':len(tokens),
          'mlx_vlm':version('mlx-vlm'),'mlx':version('mlx'),
          'created_at':datetime.now(timezone.utc).isoformat()}
    temp=manifest.with_suffix('.tmp');temp.write_text(json.dumps(meta,indent=2));temp.replace(manifest)
    print('SAMTok 4B converted with intact region vocabulary:',DEST)


if __name__=='__main__':
    main()
