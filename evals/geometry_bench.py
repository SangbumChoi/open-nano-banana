"""Replay cached soccer polygons and check normals on a known ramp."""
from pathlib import Path
import json
import time
import numpy as np
from PIL import Image, ImageDraw
from backend.runtime import _png_data
from backend.vision_tools import recolor, normals, decode

im = Image.open("evals/domain_images/IMG_2744.webp").convert("RGB")
rows = json.loads(Path("frontend/instances.json").read_text())["soccer-training"][0]
from evals.instances import detect, ort, cv2
import sys
print("480px", [r["score"] for r in rows if r["label"]=="sports-ball"])
session=ort.InferenceSession(sys.argv[1])
rows=detect(session,cv2.imread("evals/domain_images/IMG_2744.webp"),512)
masks = []
for row in rows:
    if row["label"] != "sports-ball":
        continue
    mask = Image.new("L", im.size)
    for path in row["paths"]:
        if len(path) >= 3:
            ImageDraw.Draw(mask).polygon([(x*im.width/640,y*im.height/640) for x,y in path], fill=255)
    masks.append(dict(score=row["score"],mask_png_base64=_png_data(mask)))
print([r["score"] for r in masks])
for strength in (.65,1.):
    start=time.perf_counter()
    edit=recolor(im,masks,"blue",strength)
    print(round(1000*(time.perf_counter()-start)), {k:v for k,v in edit.items() if k!="preview_base64"})
    if strength==.65:
        import base64
        import io
        Image.open(io.BytesIO(base64.b64decode(edit["preview_base64"]))).save("evals/ball.webp",lossless=True)
ramp=Image.fromarray(np.tile(np.arange(256,dtype=np.uint8),(256,1)))
out=normals({"depth_png_base64":_png_data(ramp)})
print(out["variation"])
