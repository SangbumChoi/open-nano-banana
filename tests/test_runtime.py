import unittest

from PIL import Image

from backend.planning import plan_query
from backend.runtime import execute_plan, _call_ocr
from unittest.mock import patch


class RuntimeTests(unittest.TestCase):
    def test_vlm_ocr_keeps_high_resolution_input(self):
        with patch('backend.runtime._qwen_answer', return_value='transcribed') as answer:
            result = _call_ocr(Image.new('RGB', (640, 240)), 'Read visible text', {})
        self.assertEqual(result['text'], 'transcribed')
        self.assertEqual(answer.call_args.args[0].size, (1280, 480))
        self.assertEqual(answer.call_args.kwargs['image_size'], 1280)

    def test_pipeline_reuses_region_outputs_for_depth_and_answer(self):
        calls = []

        def regions(image, query, upstream):
            calls.append(("regions", upstream))
            return [{"label": "bottle", "box": [1, 2, 9, 10], "score": 0.9}]

        def depth(image, query, upstream):
            calls.append(("depth", upstream))
            self.assertEqual(upstream["regions_1"][0]["box"], [1, 2, 9, 10])
            return {"region_depths": [{"instance_index": 0, "mean_relative_inverse_depth": 0.8}]}

        def synthesis(image, query, upstream):
            calls.append(("synthesis", upstream))
            self.assertIn("depth_1", upstream)
            return {"answer": "bottle 1"}

        plan = plan_query("Which bottle is nearest?")
        result = execute_plan(Image.new("RGB", (10, 10)), "Which bottle is nearest?", plan,
                              {"regions": regions, "depth": depth, "synthesis": synthesis})
        self.assertEqual([name for name, _ in calls], ["regions", "depth", "synthesis"])
        self.assertEqual([step["status"] for step in result["trace"]], ["ok", "ok", "ok"])

    def test_dependent_task_skips_after_upstream_failure(self):
        def fail(image, query, upstream):
            raise RuntimeError("model unavailable")

        plan = plan_query("Which bottle is nearest?")
        result = execute_plan(Image.new("RGB", (4, 4)), "Which bottle is nearest?", plan,
                              {"regions": fail, "depth": lambda *_: {}, "synthesis": lambda *_: {}})
        self.assertEqual([step["status"] for step in result["trace"]], ["error", "skipped", "skipped"])


if __name__ == "__main__":
    unittest.main()
