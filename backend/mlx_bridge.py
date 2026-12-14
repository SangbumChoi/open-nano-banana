"""Persistent MLX subprocess isolates its NumPy 2 environment from DA3 NumPy 1."""
import atexit
import base64
import io
import json
import os
from pathlib import Path
import selectors
import subprocess
import threading

ROOT = Path(__file__).resolve().parents[1]


class MLXVLM:
    def __init__(self, checkpoint):
        python = Path(os.getenv('VLM_PYTHON', str(ROOT / '.venv-vlm/bin/python')))
        if not python.is_file():
            raise RuntimeError('MLX VLM environment missing. Run sh run-local.sh first.')
        self.process = subprocess.Popen([str(python), '-u', str(ROOT / 'scripts/vlm_worker.py'), checkpoint],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.checkpoint = checkpoint
        self.lock = threading.Lock()
        self.last_metrics = {}
        atexit.register(self.close)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def generate(self, image, prompt, *, max_tokens=160, preserve_special_tokens=False, enable_thinking=False):
        buf = io.BytesIO()
        image.save(buf, format='PNG')
        payload = {'image':base64.b64encode(buf.getvalue()).decode('ascii'), 'prompt':prompt,
                   'max_tokens':max_tokens, 'preserve_special_tokens':preserve_special_tokens,
                   'enable_thinking':enable_thinking}
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError('MLX VLM worker exited. Restart the local server; no model fallback was used.')
            try:
                self.process.stdin.write(json.dumps(payload)+'\n')
                self.process.stdin.flush()
                with selectors.DefaultSelector() as selector:
                    selector.register(self.process.stdout, selectors.EVENT_READ)
                    if not selector.select(timeout=300):
                        self.close()
                        raise TimeoutError('MLX VLM did not respond within 5 minutes.')
                line = self.process.stdout.readline()
                if not line:
                    raise RuntimeError('MLX VLM worker closed its output. Inspect the server log.')
                result = json.loads(line)
                if result.get('model') != self.checkpoint:
                    raise RuntimeError('VLM worker returned an unexpected model identity.')
                if result.get('error'):
                    raise RuntimeError(result['error'])
                self.last_metrics = result.get('metrics', {})
                return result['text']
            except BrokenPipeError as exc:
                raise RuntimeError('MLX VLM worker exited. Inspect the server log.') from exc
