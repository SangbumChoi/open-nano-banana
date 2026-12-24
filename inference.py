"""Local Python SDK and command line for image questions and video tracks."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evals.references import MODEL, REVISION, digest, load_model
from evals.track_export import player
from evals.track_masks import load_sam, segment
from evals.tracking import ground


def ask_image(path, question):
    with Image.open(path) as image:
        return load_model()([image.convert('RGB')], question)


def sample(path, start, duration, fps):
    if not path.is_file():
        raise FileNotFoundError(path)
    if not all(math.isfinite(x) for x in (start, duration, fps)) or start < 0 or min(duration, fps) <= 0:
        raise ValueError('Expected nonnegative start and positive duration and fps')
    if not 1 <= duration * fps < 32:
        raise ValueError('Choose a window with 2 to 32 samples including the start')
    cap = cv2.VideoCapture(str(path))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(rate) or rate < fps:
            raise ValueError('Cannot decode video or requested fps exceeds source fps')
        first = round(start * rate)
        indices = [first + round(i * rate / fps) for i in range(int(duration * fps) + 1)]
        images = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                raise ValueError(f'Cannot read frame {index}. Check the window and codec.')
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return rate, indices, np.stack(images)
    finally:
        cap.release()


def track_video(path, targets, *, start=0, duration=4, fps=2, recover_gaps=False):
    """Return a Studio scene with absolute source timestamps and per-target IDs."""
    if isinstance(targets, str):
        targets = [targets]
    labels = {f't{i}': text.strip() for i, text in enumerate(targets)}
    if not labels or not all(labels.values()) or len(set(labels.values())) != len(labels):
        raise ValueError('Provide distinct nonempty target descriptions')
    path = Path(path)
    rate, indices, video = sample(path, start, duration, fps)
    source = dict(id='local', dataset=path.name, sha256=digest(path), fps=rate)
    processor, model = load_model(raw=True)
    tracks = {key: ground(processor, model, video, fps, f'Track {label}.')
              for key, label in labels.items()}
    del processor, model
    raw = dict(source=source, indices=indices, rate=fps, model=MODEL, revision=REVISION, tracks=tracks)
    sam = load_sam()
    scene = segment(raw, video, labels, *sam)
    if recover_gaps:
        from evals.track_recovery import recover
        scene['raw_counts'] = scene['counts']
        recover(scene, *sam)
    return scene


def save_video(scene, directory):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'tracks.json').write_text(json.dumps(scene), encoding='utf-8')
    (folder/'review.html').write_text(player({'local': scene}), encoding='utf-8')


def infer_scene(path, targets, out, *, stride=12, feedback=True):
    """SAM 3 scene masks with bounded quality-based retries."""
    from evals.feedback import infer_scene as run_scene
    return run_scene(path, targets, out, stride=stride, feedback=feedback)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    image = commands.add_parser('image', help='Ask about a local image')
    image.add_argument('path')
    image.add_argument('--question', required=True)
    video = commands.add_parser('video', help='Track objects in a local video')
    video.add_argument('path')
    video.add_argument('--target', action='append', required=True, help='Repeat per object')
    video.add_argument('--start', type=float, default=0, help='Start in seconds')
    video.add_argument('--duration', type=float, default=4, help='Window in seconds')
    video.add_argument('--fps', type=int, default=2)
    video.add_argument('--recover-gaps', action='store_true',
                       help='Try one-step optical flow and SAM 3 recovery for missing IDs')
    video.add_argument('--out', type=Path, required=True)
    scene_cmd = commands.add_parser('scene', help='Segment an image or video with automatic quality retries')
    scene_cmd.add_argument('path')
    scene_cmd.add_argument('--target', action='append', required=True)
    scene_cmd.add_argument('--stride', type=int, default=12)
    scene_cmd.add_argument('--no-feedback', action='store_true')
    scene_cmd.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    try:
        if args.command == 'scene':
            print(json.dumps(infer_scene(args.path, args.target, args.out, stride=args.stride,
                                         feedback=not args.no_feedback)))
        elif args.command == 'image':
            print(ask_image(args.path, args.question))
        else:
            scene = track_video(args.path, args.target, start=args.start, duration=args.duration, fps=args.fps,
                                recover_gaps=args.recover_gaps)
            save_video(scene, args.out)
            print(json.dumps(scene['counts']))
            print(args.out/'review.html')
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        cli.error(str(error))


if __name__ == '__main__':
    main()
