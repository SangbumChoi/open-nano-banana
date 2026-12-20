import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from backend.main import app
from evals.track_masks import track_counts,select_mask,encode
from evals.track_audit import audit


class Tracks(unittest.TestCase):
    def test_count_tracks_across_gaps(self):
        frames = [dict(items=[dict(id=i) for i in ids])
                  for ids in [('a-0','a-1'),(),('a-1','b-0')]]
        self.assertEqual(track_counts(frames),dict(per_frame=[2,0,2],unique_ids=3))

    def test_recovery_does_not_chain(self):
        from evals.track_recovery import recover
        image = encode(np.zeros((32,32,3),np.uint8))
        mask = np.zeros((1,1,32,32),bool)
        mask[0,0,8:16,8:16] = True
        old = dict(id='t0-1',mask='present',area=64)
        frames = [dict(image=image,items=items) for items in ([old],[],[])]
        with patch('evals.track_recovery.follow',return_value=[12,12]), \
             patch('evals.track_recovery.predict',return_value=(mask,[[.9]])):
            result = recover(dict(frames=frames),None,None)
        self.assertEqual(result['counts'],dict(per_frame=[1,1,0],unique_ids=1))
        self.assertEqual(frames[1]['items'][0]['recovered'],'flow+sam3')

    def test_point_connected_component(self):
        masks = np.zeros((2,20,20),bool)
        masks[:,1:6,1:6]=True
        masks[1,10:15,10:15]=True
        chosen = select_mask(masks,[.99,.8],[12,12],None)
        self.assertEqual(chosen[1].sum(),25)
        self.assertFalse(chosen[1][3,3])
        self.assertIsNone(select_mask(masks,[.99,.8],[9,9],None))

    def test_reject_identity_swap_and_missing_point(self):
        mask=encode(np.full((5,5),255,np.uint8))
        scene=dict(width=80,height=80,source=dict(fps=30),frames=[
            dict(index=i*15,time=i/2,items=[dict(id=name,point=[x,20],box=[x-2,18,5,5],area=25,mask=mask)
            for name,x in [('left-0',10),('right-0',60)]]) for i in range(9)])
        self.assertEqual(audit('matcha',scene)['left']['travel_px'],0)
        scene['frames'][2]['items'].reverse()
        self.assertEqual(audit('matcha',scene)['right']['masks'],9)
        scene['frames'][2]['items'][0]['id']='right-1'
        with self.assertRaises(AssertionError):
            audit('matcha',scene)
        scene['frames'][2]['items'].pop()
        with self.assertRaises(AssertionError):
            audit('matcha',scene)

    def test_page_and_route_allowlist(self):
        client=TestClient(app)
        self.assertIn('Video tracking',client.get('/').text)
        self.assertEqual(client.get('/tracking.html').status_code,200)
        self.assertEqual(client.get('/studio/tracks/report').status_code,404)
        with patch('backend.main.Path.is_file',return_value=False):
            self.assertEqual(client.get('/studio/tracks/pick').status_code,404)
