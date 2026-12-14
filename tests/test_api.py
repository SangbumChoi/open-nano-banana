import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app


class ApiTests(unittest.TestCase):
    def test_homepage_serves_real_upload_interface(self):
        response = TestClient(app).get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Run local pipeline", response.text)

    def test_exif_orientation_matches_preview_coordinates(self):
        image_bytes = io.BytesIO()
        exif = Image.Exif(); exif[274] = 6
        Image.new('RGB', (8,6), 'white').save(image_bytes,format='JPEG',exif=exif)
        with patch('backend.main.execute_plan',return_value={'trace':[],'results':{}}):
            response=TestClient(app).post('/run',data={'query':'Describe'},
                files={'image':('rotated.jpg',image_bytes.getvalue(),'image/jpeg')})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['image'],{'width':6,'height':8})

    def test_plan_endpoint_returns_model_free_task_graph(self):
        response = TestClient(app).post("/plan", data={"query": "Describe this image"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual([item["task"] for item in response.json()["plan"]], ["caption"])

    def test_run_endpoint_accepts_an_image_and_returns_task_trace(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (8, 6), "white").save(image_bytes, format="PNG")
        with patch("backend.main.execute_plan", return_value={
            "trace": [{"id": "caption_1", "task": "caption", "status": "ok", "duration_ms": 1.0}],
            "results": {"caption_1": {"status": "ok", "output": {"answer": "test"}}},
        }):
            response = TestClient(app).post("/run", data={"query": "Describe this image"},
                files={"image": ("scene.png", image_bytes.getvalue(), "image/png")})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["image"], {"width": 8, "height": 6})
        self.assertEqual(payload["trace"][0]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
