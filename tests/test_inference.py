import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import inference


class InferenceTests(unittest.TestCase):
    def test_local_video(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 48))
            try:
                for n in range(15):
                    writer.write(np.full((48, 64, 3), n * 10, np.uint8))
            finally:
                writer.release()
            for start, duration, rate in [(-1, 1, 1), (0, 20, 2), (2, 2, 1), (0, 1, 6)]:
                with self.assertRaises(ValueError):
                    inference.sample(path, start, duration, rate)
            points = [dict(time=i/2, xy=[20, 20], object_id=0) for i in range(3)]
            masks = np.zeros((1, 1, 48, 64), bool)
            masks[:, :, 16:24, 18:24] = True
            with patch('inference.load_model', return_value=(None, None)), \
                 patch('inference.ground', return_value=points), \
                 patch('inference.load_sam', return_value=(None, None)), \
                 patch('evals.track_masks.predict', return_value=(masks, [[.91]])):
                scene = inference.track_video(path, 'object </script>', start=1, duration=1, fps=2)
            self.assertEqual([f['index'] for f in scene['frames']], [5, 7, 10])
            self.assertEqual([f['time'] for f in scene['frames']], [1, 1.4, 2])
            self.assertEqual(scene['frames'][0]['items'][0]['box'], [18, 16, 6, 8])
            inference.save_video(scene, folder)
            self.assertEqual(json.loads((Path(folder)/'tracks.json').read_text()), scene)
            self.assertNotIn('object </script>', (Path(folder)/'review.html').read_text())

    def test_invalid_targets(self):
        for labels in [[], [' '], ['cup', 'cup']]:
            with self.assertRaises(ValueError):
                inference.track_video('missing.mp4', labels)
