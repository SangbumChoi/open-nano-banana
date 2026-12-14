import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import app
from backend.refinement import extend
from backend.studio_text import grid_cells, grid_text
from evals.dci_grid import EXPECTED, fixture


class GridTest(unittest.TestCase):
    def test_partition(self):
        cells = list(grid_cells((721, 257), 2, 3))
        self.assertEqual(cells[-1]['bounds'], [480, 128, 721, 257])
        self.assertEqual(sum((r-x)*(b-y) for x,y,r,b in (c['bounds'] for c in cells)),721*257)
        for shape in [(0,1), (7,6), (1,10)]:
            with self.assertRaises(ValueError):
                list(grid_cells((9,9), *shape))

    def test_custom_grid(self):
        cells = list(grid_cells((721,257),2,3,'130, 500','96'))
        self.assertEqual(cells[4]['bounds'],[130,96,500,257])
        for invalid in ('130', '400,200', '0,100', '60,721'):
            with self.assertRaises(ValueError):
                list(grid_cells((721,257),2,3,invalid))

    @patch('backend.samtok.ocr')
    def test_grid_api(self, read):
        read.side_effect = [{'text':word} for word in EXPECTED if word]
        buf = io.BytesIO()
        fixture().save(buf,'PNG')
        with TestClient(app) as client:
            response = client.post('/studio/grid', files={'image':('test.png',buf.getvalue())},
                                   data=dict(profile='samtok', rows=2, columns=3))
        self.assertEqual(response.status_code,200)
        result=response.json()
        self.assertEqual(len(result['cells']),6)
        self.assertEqual(read.call_count,5)
        self.assertEqual([(l['grid']['id'],l['text']) for l in result['layers'][:-1]],
                         [('r1c1','LOT A'),('r1c2','PASS'),('r2c1','LOT B'),('r2c2','PASS'),('r2c3','HOLD')])

    def test_ruled_sheet(self):
        im=fixture()
        draw=ImageDraw.Draw(im)
        for cell in grid_cells(im.size,2,3):
            x,y,r,b=cell['bounds']
            draw.rectangle((x,y,r-1,b-1),outline='black',width=2)
        words=iter(['LOT A','PASS','LOT B','PASS','HOLD'])
        result=grid_text(im,2,3,lambda _:next(words))
        self.assertEqual(len(result['layers']),5)
        for layer in result['layers']:
            x,y,r,b=layer['grid']['bounds']
            a,c,d,e=layer['box']
            self.assertTrue(x+2<=a<d<=r-2 and y+2<=c<e<=b-2)

    def test_spacing(self):
        words=iter(['LOTA','PASS','LOT B','PASS','HOLD'])
        result=grid_text(fixture(),2,3,lambda _:next(words))
        self.assertEqual(result['layers'][0]['grid']['raw'],'LOTA')
        self.assertEqual(result['layers'][0]['text'],'LOT A')
        self.assertEqual(result['layers'][1]['text'],'PASS')

    def test_multiline(self):
        image=Image.new('RGB',(240,180),'white')
        for i,text in enumerate(['LOT','PASS']):
            ImageDraw.Draw(image).text((30,10+i*80),text,fill='black',font_size=40)
        result=grid_text(image,1,1,lambda crop:'LOT\nPASS')
        self.assertEqual([l['grid']['line'] for l in result['layers']],[1,2])
        mismatch=grid_text(image,1,1,lambda crop:'LOT PASS')
        self.assertEqual(mismatch['layers'],[])
        self.assertTrue(mismatch['warnings'])

    def test_border(self):
        im=fixture().resize((120,60))
        for method in ('reflect','replicate','texture'):
            expanded=extend(im,6,method)
            self.assertEqual(expanded.size,(132,72))
            self.assertEqual(expanded.crop((6,6,126,66)).tobytes(),im.tobytes())
