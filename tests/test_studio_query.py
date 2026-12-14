import json
import unittest
from unittest.mock import patch

from PIL import Image

from backend import runtime, samtok
from backend.studio_query import route


class StudioQueryTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (100, 80))
        self.layers = [
            dict(id="a1", name="Cat 1", kind="object", box=[1, 5, 41, 75], visible=True),
            dict(id="a2", name="Cat 2", kind="object", box=[51, 5, 91, 75], visible=True),
            dict(id="t1", name="Title", kind="text", box=[11, 5, 91, 25], visible=True, text="Old"),
        ]

    def request(self, query, decision, selected=None):
        with patch.object(runtime, "_qwen_answer", return_value=json.dumps(decision)):
            return route(self.image, "compact", query, self.layers, selected)

    def test_real_layer_ids_and_explicit_hex_preserved(self):
        response = self.request("왼쪽 고양이를 #71C9F5 색으로 바꿔줘",
                                dict(action="recolor", ids=["a1"], color="blue"))
        self.assertEqual(response, dict(action="recolor", ids=["a1"], regions=[], color="#71c9f5"))

    def test_samtok_variants_and_named_colors(self):
        decision = dict(action="recolor", ids=["a1"], value="0099ff")
        self.assertEqual(self.request("Make it mint green", decision)["color"], "#98ff98")
        self.assertEqual(self.request("Turn it light blue", decision)["color"], "#add8e6")
        self.assertEqual(self.request("Tint the orange", decision)["color"], "#0099ff")
        self.assertEqual(self.request("왼쪽 고양이 흑백으로 바꿔", decision)["action"], "grayscale")
        self.assertEqual(self.request("Change Old to New",
                                      dict(action="text", ids=["t1"], value="New"))["text"], "New")

    def test_question_uses_selected_box_and_does_not_edit(self):
        output = '{"action":"answer","answer":"A small cat."}'
        with patch.object(samtok, "answer", return_value=output) as ask:
            result = route(self.image, "samtok", "What is this?", self.layers, "a2")
            context = json.loads(ask.call_args.args[1].splitlines()[-1])
            self.assertEqual(context["selected"], "a2")
            self.assertEqual(context["layers"][1]["box"], self.layers[1]["box"])
            self.assertEqual(result, dict(action="answer", answer="A small cat.", ids=[], regions=[]))
        self.assertEqual(self.request("What color is it?",
                                      dict(action="hide", ids=["a1"]))["action"], "unsupported")
        self.assertEqual(self.request("라벨에 뭐라고 써있어?",
                                      dict(action="text", ids=["t1"], text="Old"))["action"], "unsupported")

    def test_existing_text_and_slider_values(self):
        for action, value in [("brightness", -20), ("opacity", 0), ("blur", 12.5)]:
            with self.subTest(action=action):
                result = self.request("Adjust it", dict(action=action, value=value), "a1")
                self.assertEqual(result, dict(action=action, value=value, ids=["a1"], regions=[]))
        change = dict(action="text", text="Hello & <hi>")
        self.assertEqual(self.request("Rewrite it", change, "t1")["text"], change["text"])
        self.assertEqual(self.request("Rewrite it", change, "a1")["action"], "unsupported")

    def test_missing_subject_uses_same_profile_and_real_mask_dimensions(self):
        output = '{"action":"blur","target":"the woman’s hair","value":8}'
        mask = Image.new("L", self.image.size)
        mask.paste(255, (10, 3, 35, 24))
        rows = [dict(label="hair", mask_png_base64=runtime._png_data(mask), score=None)]
        with patch.object(samtok, "answer", return_value=output), \
                patch.object(samtok, "regions", return_value=rows) as segment:
            result = route(self.image, "samtok", "turn hair in to blurry", self.layers, None)
            self.assertEqual(segment.call_args.args[1:], ("Segment the woman’s hair", {}))
        self.assertEqual(result["action"], "blur")
        self.assertEqual(result["ids"], [])
        self.assertEqual(result["regions"][0]["box"], [10, 3, 35, 24])
        self.assertIsNone(result["regions"][0]["score"])

    def test_ambiguous_and_absent_objects_do_not_apply_an_edit(self):
        decision = dict(action="hide", target="kitten")
        rows = []
        for x in (10, 60):
            mask = Image.new("L", self.image.size)
            mask.paste(255, (x, 10, x + 20, 50))
            rows.append(dict(label="kitten", mask_png_base64=runtime._png_data(mask), score=0.9))
        with patch.object(runtime, "_call_regions", return_value=rows):
            result = self.request("Hide a kitten", decision)
            self.assertEqual(result["action"], "select")
            self.assertEqual(len(result["regions"]), 2)
            result = self.request("Hide both kittens", dict(decision, all=True))
            self.assertEqual(result["action"], "hide")
            self.assertEqual(len(result["regions"]), 2)
        with patch.object(runtime, "_call_regions", return_value=[]):
            self.assertEqual(self.request("Hide the kitten", decision)["action"], "unsupported")

    def test_invalid_inputs_are_rejected_before_inference(self):
        with patch.object(samtok, "answer") as ask:
            for layers, selected in [([{}], None), (self.layers * 2, None), (self.layers, "bad"),
                                     ([dict(self.layers[0], box=[0, 1, 2, float("nan")])], None)]:
                with self.assertRaises(ValueError):
                    route(self.image, "samtok", "Select the cat", layers, selected)
            ask.assert_not_called()

    def test_malformed_or_out_of_scope_decisions_never_mutate(self):
        for data in [dict(action="generate"), dict(action="unsupported"),
                     dict(action="blur", ids=["missing"]), dict(action="hide", ids=False),
                     dict(action="show", target="hair", ids=["a1"]),
                     dict(action="recolor", color="url(file.js)"),
                     dict(action="blur", value=41), dict(action="brightness", value=True),
                     dict(action="opacity", value=float("nan"))]:
            with self.subTest(data=data):
                result = self.request("Edit", data, "a1")
                self.assertEqual((result["action"], result["ids"], result["regions"]),
                                 ("unsupported", [], []))
