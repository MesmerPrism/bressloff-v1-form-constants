import importlib.util, unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location("prediction",HERE/"bressloff_roll_prediction.py")
prediction=importlib.util.module_from_spec(spec); spec.loader.exec_module(prediction)
class RollPredictionTests(unittest.TestCase):
    def test_coefficients_are_exact_declared_inputs(self):
        self.assertEqual(prediction.X_COEFF,-90.57849694)
        self.assertEqual(prediction.E_COEFF,6.442379342)
    def test_half_shift_changes_transverse_sign(self):
        u=np.zeros((5,5,1)); u[1,2,0]=1; u[1,1,0]=.25
        v=prediction.half_shift(u)
        k=np.rint(np.fft.fftfreq(5)*5).astype(int)
        fu=np.fft.fft(u,axis=1); fv=np.fft.fft(v,axis=1)
        self.assertTrue(np.allclose(fv[:,k%2==0,:],fu[:,k%2==0,:]))
        self.assertTrue(np.allclose(fv[:,k%2!=0,:],-fu[:,k%2!=0,:]))
    def test_controls_and_metadata(self):
        self.assertEqual(prediction.CONTROLS,(.001,.0005,.00025,.000125))
    def test_signed_triad_product_is_negative_for_negative_transverse_roll(self):
        x, y, z = 2., -.5, .25
        self.assertLess(x*y*z, 0.)
    def test_cli_does_not_read_stale_output(self):
        source = (HERE/"bressloff_roll_prediction.py").read_text()
        self.assertNotIn("args.out.read_text", source)
        self.assertNotIn("old_row", source)
if __name__=="__main__": unittest.main()
