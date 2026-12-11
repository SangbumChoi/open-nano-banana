import unittest

from evals.evaluator import _iou, load_cases


class EvaluationTests(unittest.TestCase):
    def test_box_iou(self):
        self.assertAlmostEqual(_iou([0, 0, 10, 10], [5, 5, 15, 15]), 1 / 7)
        self.assertEqual(_iou([0, 0, 1, 1], [2, 2, 3, 3]), 0)

    def test_jsonl_suite_requires_case_fields(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            path.write_text('{"id":"case-a","image":"image.png","query":"q",'
                            '"expected_tasks":[],"checks":[]}\n', encoding="utf-8")
            self.assertEqual(len(load_cases(path)), 1)


if __name__ == "__main__":
    unittest.main()
