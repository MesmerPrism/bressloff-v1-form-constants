import unittest
import base64
from io import BytesIO
from PIL import Image

import numpy as np
from bressloff_editions import compare, frozen, controls, preview


class EditionTest(unittest.TestCase):
    def test_preview_keeps_thin_lines(self):
        samples = np.array([[np.log(.2),0.],[np.log(.7),np.pi/2],[np.log(.03),np.pi]])
        data = preview(samples,np.array([0.,np.pi/2,.7]),20.,1.)
        im = np.asarray(Image.open(BytesIO(base64.b64decode(data,validate=True))))
        self.assertEqual(im.shape,(768,768))
        self.assertGreater(im[381:387,455:465].max(),100)
        self.assertGreater(im[381:387,370:376].max(),5)
        self.assertEqual(im[300,300],0)
        self.assertGreater(np.unique(im).size,5)

    def test_control_spacing_and_orientation(self):
        x = np.indices((192,192))[0]
        widths = []
        def render(points,angles,length,width,offset):
            widths.append((length,width,offset))
            return (x==round(np.degrees(angles[0])))
        params = dict(length_at_unit_radius=12,width_at_unit_radius=1,center_offset_px=[1,0])
        masks = controls(None,np.array([0.]),params,render)
        self.assertEqual(len(widths),4)
        self.assertTrue(all(w==(12,1,[1,0]) for w in widths))
        for deg in (0,45,90,135):
            np.testing.assert_array_equal(masks[str(deg)],x==deg)

    def test_self_and_scale_control(self):
        for name, mask in frozen().items():
            stats = compare(mask*.6, frozen())
            self.assertAlmostEqual(stats[name],1.)
            self.assertLess(stats["33b" if name=="34b" else "34b"],.5)
            self.assertAlmostEqual(compare(mask,frozen())[name],1.)

    def test_blank_or_displaced_frame(self):
        with self.assertRaises(ValueError):
            compare(np.zeros((192,192)),frozen())
        with self.assertRaises(ValueError):
            compare(np.ones((192,193)),frozen())
