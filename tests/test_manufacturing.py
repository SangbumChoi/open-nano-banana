import unittest
from PIL import Image
from backend.runtime import _png_data
from evals.manufacturing import select, inspect_row


class ManufacturingTests(unittest.TestCase):
    def test_seam_overlap_and_wrong_colors(self):
        image=Image.new('RGB',(100,60),'white')
        image.paste((10,180,20),(45,12,57,32))

        def group(left,right,x,score):
            mask=Image.new('L',(right-left,60))
            mask.paste(255,(x-left,12,x-left+12,32))
            return dict(crop=(left,0,right,60),rows=[dict(score=score,mask_png_base64=_png_data(mask))])

        instances,union=select(image,[group(0,70,45,.8),group(30,100,45,.9),
                                      group(0,100,70,.95),group(45,100,45,.99)])
        self.assertEqual(len(instances),1)
        self.assertEqual(instances[0][0],.9)
        self.assertEqual(union.getbbox(),(45,12,57,32))

    def test_separate_row_ids(self):
        caps=[(.8,(x-5,340),Image.new('L',(10,20),255)) for x in (1290,1352,1414,1478,1543,1608)]
        self.assertEqual(inspect_row(caps),[1,2,3,4,5,6])
        self.assertIsNone(inspect_row(caps[:-1])[-1])
