import unittest

import numpy as np
from PIL import Image, ImageDraw

from backend.refinement import snap
from backend.studio import fill


class RefinementTests(unittest.TestCase):
    def test_corrects_color_fringe(self):
        source = Image.new('RGB', (512, 384), 'teal')
        ImageDraw.Draw(source).rectangle((140, 40, 360, 320), fill='orange')
        coarse = Image.new('L', source.size)
        ImageDraw.Draw(coarse).rectangle((143, 42, 359, 319), fill=255)
        self.assertEqual(snap(source, coarse).getbbox(), (140, 40, 361, 321))

    def test_fill_preserves_context_and_restores_texture(self):
        pixels = np.random.default_rng(1).integers(80, 160, (256, 256, 3), dtype=np.uint8)
        source = Image.fromarray(pixels).convert('RGBA')
        mask = Image.new('L', source.size)
        ImageDraw.Draw(mask).rectangle((90, 90, 165, 165), fill=255)
        source.paste('orange', mask=mask)
        result = np.asarray(fill(source, mask))[:,:,:3]
        self.assertTrue(np.array_equal(result[np.array(mask)==0], pixels[np.array(mask)==0]))
        self.assertGreater(result[104:150,104:150].std(), 6)
