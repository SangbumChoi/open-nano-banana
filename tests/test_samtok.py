import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
from backend.main import app
from backend import samtok


class SAMTokTests(unittest.TestCase):
    def test_plan_uses_unified_vlm_and_codec_without_loading_models(self):
        with patch.dict(samtok._loaded,{},clear=True):
            response=TestClient(app).post('/plan',data={'query':'Which ball is nearest?','profile':'samtok'})
            self.assertEqual(response.status_code,200)
            nodes=response.json()['plan']
            self.assertEqual([n['task'] for n in nodes],['regions','depth','synthesis'])
            self.assertIn(samtok.CODEC_ID,nodes[0]['model'])
            self.assertEqual(nodes[1]['model'],'depth-anything/DA3-SMALL')
            self.assertEqual(nodes[2]['model'],samtok.MODEL_ID)
            self.assertEqual(samtok._loaded,{})

    def test_wrong_backbone_cannot_be_labeled_ready_as_samtok(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'model.safetensors').write_bytes(b'fixture')
            (root/'conversion.json').write_text(json.dumps({'source':'Qwen/Qwen3.5-4B','region_tokens_preserved':4098}))
            with patch.object(samtok,'MLX_PATH',root):
                self.assertFalse(samtok.profile_info()['available'])

    def test_unknown_profile_rejected(self):
        response=TestClient(app).post('/plan',data={'query':'Describe','profile':'guess'})
        self.assertEqual(response.status_code,422)

    def test_decoder_accepts_only_ordered_residual_codes(self):
        self.assertEqual(samtok.valid_region_count('<|mt_start|><|mt_0012|><|mt_2051|><|mt_end|>'),1)
        self.assertEqual(samtok.valid_region_count('None'),0)
        self.assertEqual(samtok.valid_region_count('There is no such object in the image.'),0)
        for text in ['<|mt_start|><|mt_0012|>',
                     '<|mt_start|><|mt_2051|><|mt_0012|><|mt_end|>',
                     '<|mt_start|><|mt_0012|><|mt_4096|><|mt_end|>',
                     'A cat is visible, but no mask tokens were generated.']:
            with self.subTest(text=text),self.assertRaises(ValueError):
                samtok.valid_region_count(text)

    def test_samtok_run_keeps_scores_unscored_and_does_not_call_compact_regions(self):
        blob=io.BytesIO();Image.new('RGB',(8,8)).save(blob,format='PNG')
        row={'label':'ball','score':None,'box':[1,1,5,5],'size':[8,8],'mask_png_base64':'fixture'}
        with patch.object(samtok,'regions',return_value=[row]), patch('backend.runtime._call_regions',side_effect=AssertionError('wrong model')):
            response=TestClient(app).post('/run',data={'query':'Segment the ball.','profile':'samtok'},files={'image':('x.png',blob.getvalue(),'image/png')})
        self.assertEqual(response.status_code,200)
        result=response.json()
        self.assertEqual(result['profile'],'samtok')
        self.assertEqual(result['outputs']['regions_1']['output'][0]['score'],None)
        self.assertIn(samtok.MODEL_ID,result['plan'][0]['model'])

    def test_referring_expression_is_not_collapsed_into_keywords(self):
        # Avoid importing the optional codec during a model-free test.
        import sys,types
        module=types.ModuleType('modeling.tokenizer')
        module.decode_masks=lambda *_: []
        with patch.dict(sys.modules,{'modeling.tokenizer':module}), patch.object(samtok,'answer',return_value='None') as ask:
            self.assertEqual(samtok.regions(Image.new('RGB',(8,8)),'Segment the cat on the left.',{}),[])
        self.assertEqual(ask.call_args.args[1],'Segment one COCO instance: the cat on the left')

    def test_confidence_based_controller_does_not_silently_run_compact_profile(self):
        response=TestClient(app).post('/compare',data={'query':'Describe','profile':'samtok'},files={'image':('x',b'x','image/png')})
        self.assertEqual(response.status_code,422)
