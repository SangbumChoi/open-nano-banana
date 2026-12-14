import io
import json
import sys
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image
from backend.mlx_bridge import MLXVLM


class MLXBridgeTests(unittest.TestCase):
    def bridge(self, response, events=True):
        process=MagicMock()
        process.poll.return_value=None
        process.stdin=io.StringIO()
        process.stdout=io.StringIO(json.dumps(response)+'\n')
        selector=MagicMock()
        selector.__enter__.return_value=selector
        selector.select.return_value=[('ready',1)] if events else []
        with patch.dict('os.environ',{'VLM_PYTHON':sys.executable}), patch('backend.mlx_bridge.subprocess.Popen',return_value=process), patch('backend.mlx_bridge.atexit.register'), patch('backend.mlx_bridge.selectors.DefaultSelector',return_value=selector):
            bridge=MLXVLM('current-vlm-checkpoint')
            return bridge, process, patch('backend.mlx_bridge.selectors.DefaultSelector',return_value=selector)

    def test_rejects_mismatched_model_identity(self):
        bridge,_,selector=self.bridge({'model':'old-demo-model','text':'answer'})
        with selector, self.assertRaisesRegex(RuntimeError,'model identity'):
            bridge.generate(Image.new('RGB',(8,8)),'read text')

    def test_surfaces_model_error_without_fallback(self):
        bridge,_,selector=self.bridge({'model':'current-vlm-checkpoint','error':'weights incompatible'})
        with selector, self.assertRaisesRegex(RuntimeError,'weights incompatible'):
            bridge.generate(Image.new('RGB',(8,8)),'read text')

    def test_timeout_stops_worker(self):
        bridge,process,selector=self.bridge({},events=False)
        with selector, self.assertRaises(TimeoutError):
            bridge.generate(Image.new('RGB',(8,8)),'read text')
        process.terminate.assert_called_once()

    def test_transfers_image_and_returns_worker_text(self):
        bridge,process,selector=self.bridge({'model':'current-vlm-checkpoint','text':'OPEN NANA TEST'})
        with selector:
            answer=bridge.generate(Image.new('RGB',(8,8)),'read text')
        self.assertEqual(answer,'OPEN NANA TEST')
        sent=json.loads(process.stdin.getvalue())
        self.assertEqual(sent['prompt'],'read text')
        self.assertTrue(sent['image'])
