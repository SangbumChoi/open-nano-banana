import unittest

from backend.planning import plan_query, target_phrase, validate_plan


class PlanningTests(unittest.TestCase):
    def test_promptable_segmentation_uses_one_unified_sam_model(self):
        plan = plan_query("Segment the red cup")
        self.assertEqual([node.task for node in plan], ["regions"])
        self.assertIn("sam3", plan[0].model)

    def test_nearest_object_composes_grounding_and_depth(self):
        plan = plan_query("Which bottle is nearest?")
        self.assertEqual([node.task for node in plan], ["regions", "depth", "synthesis"])
        self.assertEqual(plan[1].depends_on, (plan[0].id,))
        self.assertEqual(plan[2].depends_on, (plan[0].id, plan[1].id))

    def test_ocr_with_named_region_composes_grounding_and_ocr(self):
        plan = plan_query("Read the label on the nearest bottle")
        self.assertEqual([node.task for node in plan], ["regions", "depth", "ocr", "synthesis"])
        self.assertEqual(plan[1].depends_on, (plan[0].id,))
        self.assertEqual(plan[2].depends_on, (plan[0].id,))

    def test_caption_query_does_not_load_extra_models(self):
        plan = plan_query("Describe this image")
        self.assertEqual([node.task for node in plan], ["caption"])

    def test_korean_intents_select_the_right_task_family(self):
        self.assertEqual([node.task for node in plan_query("빨간 컵을 찾아줘")], ["regions"])
        self.assertEqual([node.task for node in plan_query("가장 가까운 병은 뭐야?")],
                         ["regions", "depth", "synthesis"])

    def test_target_phrase(self):
        self.assertEqual(target_phrase("Segment the red cup"), "red cup")
        self.assertEqual(target_phrase("Read the label on the nearest bottle"), "bottle")
        self.assertEqual(target_phrase("Read the text on the tea box"), "tea box")
        self.assertEqual(target_phrase("Which bottle is nearest?"), "bottle")

    def test_plan_is_valid_and_empty_query_rejected(self):
        validate_plan(plan_query("Find the dog and segment it"))
        with self.assertRaises(ValueError):
            plan_query("  ")


if __name__ == "__main__":
    unittest.main()
