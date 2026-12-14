"""Model-free checks for translating VLM output into disjoint editor layers."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend import discovery, runtime, samtok
from backend.vision_tools import decode


def proposal(image, name, *rectangles, score=None):
    mask = Image.new("L", image.size)
    for box in rectangles:
        mask.paste(255, box)
    return dict(label=name, score=score, mask_png_base64=runtime._png_data(mask))


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (40, 20))

    def test_union_duplicate_and_empty_masks_do_not_become_layers(self):
        left, right = (1, 2, 17, 18), (18, 3, 39, 17)
        rows = [
            proposal(self.image, "all cups", left, right),
            proposal(self.image, "cup", right),
            proposal(self.image, "cup", left, score=.4),
            proposal(self.image, "cup", left, score=.8),
            proposal(self.image, "unseen"),
        ]
        layers = discovery.clean_regions(self.image, rows, original_size=(80, 40))
        self.assertEqual([r["label"] for r in layers], ["Cup 1", "Cup 2"])
        self.assertEqual([r["score"] for r in layers], [.8, None])
        for layer, expected in zip(layers, [left, right]):
            mask = decode(layer["mask_png_base64"])
            self.assertEqual(mask.size, (80, 40))
            self.assertEqual(mask.getbbox(), tuple(v * 2 for v in expected))
            self.assertEqual(layer["box"], list(mask.getbbox()))

    def test_overlaps_are_assigned_once_even_with_a_limit(self):
        rows = [
            proposal(self.image, "a logo", (5, 5, 10, 10)),
            proposal(self.image, "the bag", (2, 1, 28, 19)),
            proposal(self.image, "hat", (26, 2, 39, 18)),
        ]
        layers = discovery.clean_regions(self.image, rows, limit=2)
        self.assertEqual([r["label"] for r in layers], ["Bag", "Hat"])
        masks = [np.asarray(decode(r["mask_png_base64"])) > 0 for r in layers]
        self.assertFalse((masks[0] & masks[1]).any())
        self.assertTrue(masks[0][7, 7])  # Omitted logo stays on the bag.
        self.assertTrue(masks[1][7, 27])

    def test_size_mismatch_and_unknown_profile_are_rejected(self):
        with self.assertRaises(ValueError):
            discovery.clean_regions(self.image, [proposal(Image.new("RGB", (10, 5)), "hat")])
        with self.assertRaises(ValueError):
            discovery.discover(self.image, "invalid")

    def test_surround_and_nested_artwork_only_collapsed_on_automatic_import(self):
        rows = [
            proposal(self.image, "the room", (0, 0, 40, 20)),
            proposal(self.image, "box", (7, 1, 29, 19)),
            proposal(self.image, "printed logo", (11, 5, 17, 9)),
        ]
        self.assertEqual(len(discovery.clean_regions(self.image, rows)), 3)
        layer, = discovery.clean_regions(self.image, rows, automatic=True)
        self.assertEqual(layer["label"], "Box")
        self.assertEqual(decode(layer["mask_png_base64"]).getpixel((12, 6)), 255)

    def test_stronger_overlapping_class_owns_product_and_printed_pixels(self):
        rows = [
            proposal(self.image, "vase", (6, 2, 24, 17), score=.94),
            proposal(self.image, "flower", (7, 3, 23, 16), score=.46),
            proposal(self.image, "flower", (10, 9, 20, 14), score=.89),
            proposal(self.image, "flower", (25, 1, 35, 11), score=.92),
        ]
        layers = discovery.clean_regions(self.image, rows, automatic=True)
        self.assertEqual([r["label"] for r in layers], ["Vase", "Flower"])
        self.assertEqual(layers[0]["box"], [6, 2, 24, 17])

    def test_compact_retries_empty_list_once_and_supports_object_json(self):
        with patch.object(runtime, "_qwen_answer", side_effect=["[]", '[{"name": "Bird"}]']) as ask, \
                patch.object(runtime, "_call_regions", return_value=[]) as segment:
            result = discovery.discover(self.image, "compact")
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(segment.call_args.args[1], "bird")
        self.assertEqual(result["regions"], [])
        self.assertTrue(result["warnings"])

    def test_compact_uses_bounded_distinct_concepts_and_full_resolution(self):
        image = Image.new("RGB", (3072, 1024))

        def segment(source, query, context):
            self.assertEqual(source.size, (1536, 512))
            if context["concept"] == "flower":
                return [proposal(source, query, (120, 16, 600, 480), score=.9)]
            return []

        response = 'JSON: ["a flower", "flower", "#bad", "tree", "car", "boat"]'
        with patch.object(runtime, "_qwen_answer", return_value=response), \
                patch.object(runtime, "_call_regions", side_effect=segment) as calls:
            result = discovery.discover(image, "compact")
        self.assertEqual([c.args[1] for c in calls.call_args_list], ["flower", "tree", "car"])
        layer, = result["regions"]
        self.assertEqual(layer["box"], [240, 32, 1200, 960])
        self.assertEqual(layer["model"], runtime.SAM3_ID)
        self.assertEqual(layer["size"], list(image.size))

    def test_dense_prompt_keeps_tokens_and_decodes_associated_masks_together(self):
        # Mock optional tokenizer imports so this test can run without torch.
        masks = np.zeros((2, 20, 40), dtype=bool)
        masks[0, 2:8, 3:14] = True
        masks[1, 4:9, 21:32] = True
        modules = {
            "datalib.mask_tokens": types.SimpleNamespace(
                text_to_codes=lambda text: [1, 2, 3], codes_to_text=str),
            "modeling.tokenizer.helpers": types.SimpleNamespace(answer_part=lambda s: s),
            "modeling.tokenizer": types.SimpleNamespace(
                parse_grounded_caption=lambda s: ("", [("the cup", [1, 2])]),
                decode_masks=lambda codec, source, seq: masks if seq == "23" else []),
        }
        with patch.dict(sys.modules, modules), patch.object(samtok, "codec"), \
                patch.object(samtok, "vlm") as vlm, patch.object(runtime, "_call_regions") as compact:
            vlm.return_value.generate.return_value = "caption"
            layers = discovery.discover(self.image, "samtok")["regions"]
        compact.assert_not_called()
        self.assertEqual([r["label"] for r in layers], ["Cup 1", "Cup 2"])
        self.assertTrue(all(r["score"] is None and r["model"] == samtok.MODEL_ID for r in layers))
        kwargs = vlm.return_value.generate.call_args.kwargs
        self.assertFalse(kwargs["enable_thinking"])
        self.assertTrue(kwargs["preserve_special_tokens"])

    def test_ungrounded_caption_retries_same_model_without_inventing_masks(self):
        with patch.object(discovery, "_dense_regions", return_value=[]), \
                patch.object(samtok, "answer", return_value="mug, flower"), \
                patch.object(samtok, "regions", side_effect=[ValueError(), []]) as segment, \
                patch.object(runtime, "_call_regions") as compact:
            result = discovery.discover(self.image, "samtok")
        compact.assert_not_called()
        self.assertEqual(segment.call_count, 2)
        self.assertEqual(result["regions"], [])
        self.assertTrue(any("No objects found" in w for w in result["warnings"]))
