"""Local JSON-line IPC worker. Stdout is reserved for responses, not model logs."""
import base64
from contextlib import redirect_stdout
import io
import json
import sys
import traceback

checkpoint = sys.argv[1]
model = processor = config = None

for line in sys.stdin:
    try:
        with redirect_stdout(sys.stderr):
            from PIL import Image
            from mlx_vlm import load, generate
            from mlx_vlm.prompt_utils import apply_chat_template
            from mlx_vlm.utils import load_config
            if model is None:
                model, processor = load(checkpoint)
                config = load_config(checkpoint)
            request = json.loads(line)
            image = Image.open(io.BytesIO(base64.b64decode(request['image']))).convert('RGB')
            prompt = apply_chat_template(processor, config, request['prompt'], num_images=1,
                                         enable_thinking=request.get('enable_thinking', False))
            max_tokens = int(request.get('max_tokens', 160))
            if not 1 <= max_tokens <= 1024:
                raise ValueError('Generation limit must be between 1 and 1024 tokens')
            import mlx.core as mx
            mx.reset_peak_memory()
            result = generate(model, processor, prompt, image=[image], max_tokens=max_tokens,
                              skip_special_tokens=not request.get('preserve_special_tokens', False),
                              temperature=0.0, verbose=False)
            response = {'text':result.text.strip(), 'model':checkpoint,
                        'metrics':{key:getattr(result,key,None) for key in
                                   ('prompt_tokens','generation_tokens','prompt_tps','generation_tps','peak_memory')}}
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        response = {'error':f'{type(exc).__name__}: {exc}', 'model':checkpoint}
    print(json.dumps(response), flush=True)
