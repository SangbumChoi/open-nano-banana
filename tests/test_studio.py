"""Studio HTTP and compositing checks with local perception calls mocked."""
import base64
import io
import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import studio
from backend.main import app


def upload(image, fmt="PNG", **options):
    stream = io.BytesIO()
    image.save(stream, format=fmt, **options)
    return {"image": ("photo." + fmt.lower(), stream.getvalue(), "image/" + fmt.lower())}


def decode_tile(data):
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
        return image.copy()


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.source = Image.new("RGBA", (104, 68), "#3050a0")
        shape = Image.new("L", self.source.size)
        ImageDraw.Draw(shape).rounded_rectangle((12, 8, 85, 59), 9, fill=255)
        label = Image.new("L", self.source.size)
        ImageDraw.Draw(label).text((30, 20), "AB", fill=255, font_size=22)
        label = label.point(lambda value: 255 if value > 127 else 0)
        self.source.paste("#ee6633", mask=shape)
        self.source.paste("#ffffff", mask=label)
        self.obj = dict(label="Card", mask_png_base64=studio._png_data(shape))
        self.line = dict(text="AB", font_weight=700, color="#ffffff",
                         mask_png_base64=studio._png_data(label))
        self.catalog = [dict(id="a1", kind="object", name="Card", box=list(shape.getbbox()),
                             visible=True)]
        self.form = dict(profile="samtok", query="Select the label", selected="a1",
                         layers=json.dumps(self.catalog))

    def assert_stack(self, scene, source):
        self.assertEqual((scene["width"], scene["height"]), source.size)
        canvas = Image.new("RGBA", source.size)
        for row in reversed(scene["layers"]):
            x1, y1, x2, y2 = row["box"]
            tile = decode_tile(row["png"])
            self.assertEqual(tile.mode, "RGBA")
            self.assertEqual(tile.size, (x2 - x1, y2 - y1))
            canvas.alpha_composite(tile, dest=(x1, y1))
        self.assertEqual(canvas.tobytes(), source.tobytes())

    def test_import_reconstructs_original_with_lettering_on_top_of_object(self):
        with (patch.object(studio.discovery, "discover", return_value={"regions": [self.obj]}),
              patch.object(studio.studio_text, "extract_text", return_value={"layers": [self.line]})):
            response = self.client.post("/studio/import", files=upload(self.source))
        self.assertEqual(response.status_code, 200)
        scene = response.json()
        self.assertEqual(scene["profile"], "compact")
        self.assertEqual([r["kind"] for r in scene["layers"]], ["text", "object", "background"])
        text, obj, base = scene["layers"]
        self.assertEqual((text["text"], text["font_weight"], text["color"]), ("AB", 700, "#ffffff"))
        self.assertEqual(obj["box"], [12, 8, 86, 60])
        self.assertEqual(base["box"], [0, 0, *self.source.size])
        self.assertEqual(decode_tile(obj["png"]).getpixel((0, 0))[3], 0)
        self.assert_stack(scene, self.source)

    def test_transparency_and_duplicate_object_do_not_double_paint(self):
        self.source.putpixel((16, 40), (100, 180, 0, 127))
        self.source.putpixel((17, 40), (0, 0, 0, 0))
        scene = studio.decompose(self.source, [self.obj, self.obj], [self.line])
        self.assertEqual([r["kind"] for r in scene["layers"]], ["text", "object", "background"])
        self.assert_stack(scene, self.source)

    def test_exif_rotation_precedes_both_model_calls_and_crop_coordinates(self):
        exif = Image.Exif()
        exif[274] = 6
        files = upload(self.source.convert("RGB"), "JPEG", exif=exif)
        with (patch.object(studio.discovery, "discover", return_value={"regions": []}) as objects,
              patch.object(studio.studio_text, "extract_text", return_value={"layers": []}) as text):
            response = self.client.post("/studio/import", files=files, data={"profile": "samtok"})
        self.assertEqual(response.status_code, 200)
        with Image.open(io.BytesIO(files["image"][1])) as photo:
            oriented = photo.transpose(Image.Transpose.ROTATE_270)
        for call in (objects, text):
            image, profile = call.call_args.args
            self.assertEqual((image.mode, image.size, profile), ("RGB", (68, 104), "samtok"))
            self.assertEqual(image.tobytes(), oriented.tobytes())
        self.assert_stack(response.json(), oriented.convert("RGBA"))

    def test_invalid_profile_and_file_rejected_without_inference(self):
        invalid = {"image": ("broken.png", b"not a picture", "image/png")}
        too_wide = upload(Image.new("RGB", (8193, 1)))
        with (patch.object(studio, "analyze") as analyze,
              patch.object(studio.studio_query, "route") as route):
            for url in ("/studio/import", "/studio/query"):
                for files, profile, code in [(upload(self.source), "unknown", 422),
                                             (invalid, "compact", 400),
                                             (too_wide, "samtok", 413)]:
                    with self.subTest(url=url, code=code):
                        response = self.client.post(url, files=files, data=dict(self.form, profile=profile))
                        self.assertEqual(response.status_code, code)
            analyze.assert_not_called()
            route.assert_not_called()

    def test_partial_failure_returns_surviving_layers_with_warning(self):
        for failed, surviving in (("Text", "object"), ("Object", "text")):
            with (self.subTest(failed=failed), self.assertLogs(studio.log, level="ERROR"),
                  patch.object(studio.discovery, "discover", return_value={"regions": [self.obj]}) as obj,
                  patch.object(studio.studio_text, "extract_text", return_value={"layers": [self.line]}) as text):
                (text if failed == "Text" else obj).side_effect = RuntimeError("offline")
                response = self.client.post("/studio/import", files=upload(self.source))
                self.assertEqual(response.status_code, 200)
                scene = response.json()
                self.assertIn(failed + " detection failed", scene["warnings"][0])
                self.assertEqual([r["kind"] for r in scene["layers"]], [surviving, "background"])
                self.assert_stack(scene, self.source)

    def test_unavailable_models_do_not_silently_return_background_only(self):
        with (self.assertLogs(studio.log, level="ERROR"),
              patch.object(studio.discovery, "discover", side_effect=RuntimeError("offline")),
              patch.object(studio.studio_text, "extract_text", side_effect=RuntimeError("offline"))):
            response = self.client.post("/studio/import", files=upload(self.source))
        self.assertEqual(response.status_code, 503)

    def test_query_forwards_selection_and_returns_new_region_and_aligned_patch(self):
        region = dict(self.obj, label="Label", mask_png_base64=self.line["mask_png_base64"])
        with patch.object(studio.studio_query, "route",
                          return_value=dict(action="select", ids=[], regions=[region])) as route:
            response = self.client.post("/studio/query", files=upload(self.source), data=self.form)
        self.assertEqual(response.status_code, 200)
        image, profile, query, catalog, selected = route.call_args.args
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.tobytes(), self.source.convert("RGB").tobytes())
        self.assertEqual((profile, query, catalog, selected),
                         ("samtok", self.form["query"], self.catalog, "a1"))
        result = response.json()
        self.assertEqual((result["profile"], result["action"]), ("samtok", "select"))
        self.assertNotIn("regions", result)
        layer, = result["layers"]
        self.assertEqual((layer["kind"], layer["name"]), ("object", "Label"))
        mask = studio.decode(region["mask_png_base64"])
        self.assertEqual(layer["box"], list(mask.getbbox()))
        pixels, fill = decode_tile(layer["png"]), decode_tile(layer["patch"])
        self.assertNotEqual(pixels.tobytes(), fill.tobytes())
        for tile in (pixels, fill):
            self.assertEqual(tile.getchannel("A").tobytes(), mask.crop(mask.getbbox()).tobytes())

    def test_query_rejects_bad_catalog_and_unaligned_regions(self):
        with patch.object(studio.studio_query, "route") as route:
            for layers in ("{broken", " " * 100001):
                response = self.client.post("/studio/query", files=upload(self.source),
                                            data=dict(self.form, layers=layers))
                self.assertEqual(response.status_code, 422)
            route.assert_not_called()
            for mask in (Image.new("L", self.source.size), Image.new("L", (3, 3), 255)):
                route.return_value = dict(action="select", regions=[
                    dict(self.obj, mask_png_base64=studio._png_data(mask))])
                response = self.client.post("/studio/query", files=upload(self.source), data=self.form)
                self.assertEqual(response.status_code, 422)
