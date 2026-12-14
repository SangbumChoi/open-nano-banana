import base64
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from backend import studio_text


def mask(layer):
    return Image.open(io.BytesIO(base64.b64decode(layer['mask_png_base64'])))


class StudioTextTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new('RGB', (500, 200), '#183044')
        ImageDraw.Draw(self.image).text((20, 40), 'Hello World', font_size=48, fill='#f0da6e')
        self.row = {'text': 'Hello World', 'bbox_2d': [30, 240, 580, 470]}

    def test_compact_refines_approximate_box_and_preserves_original(self):
        original = self.image.tobytes()
        with patch.object(studio_text.runtime, '_qwen_answer',
                          return_value=json.dumps([self.row])) as ask:
            result = studio_text.extract_text(self.image, 'compact')
        self.assertEqual(ask.call_args.args[0].size, (1280, 512))
        self.assertEqual(result['warnings'], [])
        layer, = result['layers']
        self.assertEqual(layer['text'], self.row['text'])
        self.assertEqual(layer['color'], '#f0da6e')
        self.assertEqual(layer['background_color'], '#183044')
        self.assertIn(layer['font_weight'], (400, 700))
        ink = mask(layer)
        self.assertEqual(ink.mode, 'L')
        self.assertEqual(ink.size, self.image.size)
        self.assertEqual(layer['box'], list(ink.getbbox()))
        printed = np.any(np.asarray(self.image) != [24, 48, 68], axis=2)
        np.testing.assert_array_equal(np.asarray(ink), printed * 255)
        self.assertEqual(self.image.tobytes(), original)

    def test_samtok_separates_lines_and_deduplicates(self):
        ImageDraw.Draw(self.image).text((20, 95), 'second row', font_size=40, fill='white')
        second = {'text': 'second row', 'bbox_2d': [.03, .48, .5, .7]}
        raw = json.dumps([self.row, second, self.row])
        with (patch.object(studio_text.samtok, 'answer', return_value=raw) as ask,
              patch.object(studio_text.runtime, '_qwen_answer', side_effect=AssertionError)):
            layers = studio_text.extract_text(self.image, 'samtok')['layers']
        self.assertEqual(ask.call_args.kwargs['side'], 1280)
        self.assertEqual([layer['text'] for layer in layers], ['Hello World', 'second row'])
        first_ink, second_ink = (np.asarray(mask(layer)) for layer in layers)
        self.assertFalse(first_ink[95:].any())
        self.assertFalse(second_ink[:95].any())

    def test_recovers_single_title_if_vlm_misses_its_location(self):
        row = dict(self.row, bbox_2d=[100, 30, 800, 90])
        with patch.object(studio_text.samtok, 'answer', return_value=json.dumps([row])):
            layer, = studio_text.extract_text(self.image, 'samtok')['layers']
        self.assertGreater(layer['box'][1], 40)
        ink = np.any(np.asarray(self.image) != [24, 48, 68], axis=2)
        np.testing.assert_array_equal(np.asarray(mask(layer)) > 0, ink)

    def test_shaded_label_recovers_letters_outside_short_box(self):
        t = np.linspace(0, 1, 480)[None, :, None]
        background = (1 - t) * [12, 25, 170] + t * [120, 65, 185]
        image = Image.fromarray(np.repeat(background.astype('uint8'), 320, axis=0))
        ImageDraw.Draw(image).text((80, 95), 'DEMO', font_size=92, stroke_width=3, fill='#eee5cc')
        row = {'text': 'DEMO', 'bbox_2d': [160, 300, 700, 480]}
        raw = '```json\n' + json.dumps([row]) + '\n```'
        with patch.object(studio_text.samtok, 'answer', return_value=raw):
            layer, = studio_text.extract_text(image, 'samtok')['layers']
        self.assertEqual(layer['color'], '#eee5cc')
        self.assertEqual(layer['font_weight'], 700)
        self.assertGreater(layer['box'][3], 170)
        ink = np.asarray(image)[:, :, 1] > 120
        self.assertGreater((np.asarray(mask(layer))[ink] > 0).mean(), .98)

    def test_missing_text_and_unreliable_model_responses(self):
        with patch.object(studio_text.runtime, '_qwen_answer') as ask:
            ask.return_value = '[]'
            self.assertEqual(studio_text.extract_text(self.image, 'compact'),
                             {'layers': [], 'warnings': []})
            for raw in ('not JSON', '[{}]', '[null]', '[{"text": "fake", "bbox": [-1,0,1,2]}]',
                        '[{"text": "x", "bbox": [0,1,1,0]}]', '[{"text": [], "bbox": [0,1,2,3]}]',
                        '[{"text": "x", "bbox": [1,2,NaN,4]}]'):
                with self.subTest(raw=raw):
                    ask.return_value = raw
                    result = studio_text.extract_text(self.image, 'compact')
                    self.assertEqual(result['layers'], [])
                    self.assertTrue(result['warnings'])

    def test_rejects_imagined_text_on_blank_solid_and_noisy_patches(self):
        blank = Image.new('RGB', self.image.size, 'white')
        solid = blank.copy()
        ImageDraw.Draw(solid).rectangle((20, 50, 270, 90), fill='black')
        pixels = np.random.default_rng(12).integers(0, 256, (200, 500, 3), dtype=np.uint8)
        with patch.object(studio_text.runtime, '_qwen_answer', return_value=json.dumps([self.row])):
            for image in (blank, solid, Image.fromarray(pixels)):
                self.assertEqual(studio_text.extract_text(image, 'compact')['layers'], [])

    def test_unknown_profile_does_not_call_a_model(self):
        with self.assertRaises(ValueError):
            studio_text.extract_text(self.image, 'legacy')
