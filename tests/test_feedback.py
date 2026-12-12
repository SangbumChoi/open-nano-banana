import unittest
from unittest.mock import patch
from PIL import Image
from backend import compare as controller
from backend.runtime import _png_data


class Feedback(unittest.TestCase):
    @patch.dict("os.environ", {"ROUTER_GGUF":"stub"})
    def test_pose_recovery(self):
        image = Image.new("RGB", (32,32))
        mask = Image.new("L",image.size)
        mask.paste(255,(1,1,20,20))
        row = dict(mask_png_base64=_png_data(mask),score=.8,label="person",box=[1,1,20,20])
        raw = '{"intent":"joints","targets":[],"tools":["pose"],"color":""}'
        with patch.object(controller,"decide",return_value=raw), patch.object(
            controller,"pose",side_effect=[{"people":[]},{"people":[{"coco_index_xy":[[1,2,3]]*6}]}]
        ) as pose, patch.object(controller,"_call_regions",return_value=[row]), patch.object(
            controller,"_qwen_answer",return_value="answer"):
            trace = controller.compare(image,"Show each player's body keypoints.")
        self.assertEqual([s["task"] for s in trace],
                         ["text router","pose","segment person","pose crops","answer"])
        self.assertEqual(pose.call_args.args[1],[row["box"]])
        self.assertTrue(trace[1]["review"])
        self.assertFalse(trace[3]["review"])
        self.assertEqual(trace[3]["inputs"],[2,3])
