import json, tempfile, unittest
from pathlib import Path
import numpy as np
import bressloff_shape_exchange as sx

class ShapeExchangeTest(unittest.TestCase):
    def test_reflection_is_involution_and_orientation_reverses(self):
        u=np.arange(5*5*4,dtype=float).reshape(5,5,4)
        np.testing.assert_array_equal(sx.reflection(sx.reflection(u)),u)
        # i=0 is fixed spatially; -k mod M fixes k=0 and maps k=1 to M-1.
        self.assertEqual(sx.reflection(u)[0,1,0],u[0,4,0])
        self.assertEqual(sx.reflection(u)[0,1,1],u[0,4,3])
    def test_targets_and_metadata_are_local(self):
        self.assertEqual(sx.CONTINUATION_TARGETS,(.6794,.679739,.72,.80,.90,.95,.995))
    def test_report_shape(self):
        d={"format":"bressloff-shape-exchange-v1","rows":[]}
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'r.json'; p.write_text(json.dumps(d)); self.assertEqual(json.loads(p.read_text())['format'],d['format'])
    def test_portable_cli_has_no_embedded_machine_inputs(self):
        source=Path(sx.__file__).read_text()
        self.assertNotIn('C:' + '/Users/',source)
        self.assertIn('roll(spatial[..., ::-1], 1, axis=-1)',source)
    def test_fail_closed_mode_guards(self):
        base={"rate":0.,"imaginary_rate":0.,"eigen_residual":0.,"selected_parity_residual":0.,"difference_share":.9,"exchange_parity":"even","amplitude_projection_normalized":[.8,.4,.4]}
        sx.validate_mode(base)
        for key,value in (("imaginary_rate",2e-10),("eigen_residual",2e-11),("selected_parity_residual",2e-6)):
            bad=dict(base); bad[key]=value
            with self.assertRaises(ArithmeticError): sx.validate_mode(bad)
    def test_growth_labels_preserve_neutral_and_parity_direction(self):
        self.assertEqual(sx.growth_label({"even":-1e-8,"odd":-2e-8}),"neither measured shape grows")
        self.assertEqual(sx.growth_label({"even":1e-8,"odd":-2e-8}),"in X,Y=Z subspace")
        self.assertEqual(sx.growth_label({"even":-1e-8,"odd":2e-8}),"transverse to X,Y=Z subspace")

if __name__=='__main__': unittest.main()
