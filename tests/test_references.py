import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from evals import references as refs


class ReferenceTests(unittest.TestCase):
    def test_origins_and_queries(self):
        self.assertEqual(len({c['source'] for c in refs.CASES}),5)
        self.assertEqual(len({c['local'] for c in refs.CASES}),len(refs.CASES))
        for c in refs.CASES:
            self.assertIn(c['dataset'],c['source'])
            self.assertTrue(c['query'])
            if 'frames' in c:
                self.assertRegex(c['url'],r'/resolve/[a-f0-9]{40}/videos/.*\.mp4$')
                self.assertRegex(c['sha256'],r'^[a-f0-9]{64}$')
                self.assertEqual(c['frames'],sorted(set(c['frames'])))
                self.assertTrue(c['license'] and c['expected'])
            else:
                self.assertIn('/images/'+c['asset'],c['source'])

    def test_order_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(refs,'OUT',Path(tmp)):
            video = Path(tmp)/'fixture.avi'
            writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),5,(48,32))
            for i in range(6):
                writer.write(np.full((32,48,3),i*40,np.uint8))
            writer.release()
            case=dict(id='clip',local=video.name,fps=5,frames=[0,2,5],sha256=refs.digest(video))
            row,images=refs.extract(case)
            self.assertEqual([s['seconds'] for s in row['samples']],[0,.4,1])
            for im,expected in zip(images,[0,80,200]):
                self.assertAlmostEqual(float(np.asarray(im).mean()),expected,delta=3)
            with self.assertRaises(ValueError):
                refs.extract(dict(case,sha256='0'*64))
            self.assertEqual(refs.extract(refs.CASES[0])[1],[])

    def test_unambiguous_counts(self):
        for answer in ('2','Two.', 'Two opposing gripper jaws are visible at the bottom of the first image.'):
            self.assertTrue(refs.correct(answer,'two'))
        for answer in ('one','one or two','two jaws are not visible','two or three'):
            self.assertFalse(refs.correct(answer,'two'))
        self.assertFalse(refs.correct('left or right','right'))
