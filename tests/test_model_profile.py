import unittest
from unittest.mock import patch
from backend import config
from backend.planning import MODEL_FOR_TASK


class ModelProfileTests(unittest.TestCase):
    def test_language_tasks_share_current_vlm(self):
        for task in ('ocr', 'caption', 'synthesis'):
            self.assertEqual(MODEL_FOR_TASK[task][0], config.QWEN_VL_ID)
        self.assertEqual(config.QWEN_VL_ID, 'Qwen/Qwen3.5-4B')
        self.assertEqual(MODEL_FOR_TASK['regions'][0], 'facebook/sam3')
        self.assertEqual(MODEL_FOR_TASK['depth'][0], 'depth-anything/DA3-SMALL')

    def test_apple_uses_explicit_quantized_vlm_not_a_small_text_model(self):
        with patch.dict('os.environ', {'VLM_BACKEND':'auto'}), patch('platform.system', return_value='Darwin'), patch('platform.machine', return_value='arm64'):
            self.assertEqual(config.vlm_backend(), 'mlx')
            self.assertEqual(config.MLX_MODEL_ID, 'mlx-community/Qwen3.5-4B-4bit')

    def test_non_apple_uses_transformers(self):
        with patch.dict('os.environ', {'VLM_BACKEND':'auto'}), patch('platform.system', return_value='Linux'):
            self.assertEqual(config.vlm_backend(), 'transformers')

    def test_invalid_runtime_does_not_silently_fallback(self):
        with patch.dict('os.environ', {'VLM_BACKEND':'legacy'}):
            with self.assertRaises(ValueError):
                config.vlm_backend()
