"""Fresh video QA, grounding, masks, motion checks and Studio playback."""
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def browser_check(script='tracking'):
    import uvicorn
    from backend.main import app
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        url = 'http://127.0.0.1:'+str(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app,log_level='warning'))
        thread = threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            if not server.started:
                raise RuntimeError('Studio did not start')
            subprocess.run(['node',f'evals/dci/{script}.cjs',url],cwd=ROOT,check=True,timeout=180)
        finally:
            server.should_exit=True
            thread.join(timeout=10)


def main():
    for stage in ('references --fetch --infer','tracking','track_masks','track_audit','track_export'):
        print('Running',stage,flush=True)
        subprocess.run([sys.executable,'-u','-m',*('evals.'+stage).split()],cwd=ROOT,check=True)
    browser_check()
    browser_check("geometry")


if __name__=='__main__':
    main()
