import base64
import json
import subprocess
import unittest
import numpy as np
from temporal import ROOT
from temporal_fields import initial, rhs, project, simulate


class SpatialTest(unittest.TestCase):
    def test_equivalent_to_field(self):
        node = """
          const {Field, project}=require('./viewer/coupled-core.js');
          const f=new Field({frequency:11,dt:.25,seed:1});
          f.advance(128);
          console.log(JSON.stringify([Array.from(f.e), Array.from(f.i),Array.from(project(f.e,32,64))]));
        """
        e,i,p = json.loads(subprocess.check_output(["node","-e",node],cwd=ROOT))
        u = initial([1])
        for step in range(128):
            y = .8/(1+np.exp(-50*(np.sin(2*np.pi*11*step*.25/1000)-.8)))
            u += .25*rhs(u,y)
        np.testing.assert_allclose(u[:2,0].reshape(2,-1),[e,i],atol=1e-12,rtol=0.)
        np.testing.assert_allclose(project(u[0,0],64).ravel(),p,atol=1e-12,rtol=0.)

    def test_homogeneous_invariance(self):
        e = np.full((3,1,32,32),.2)
        e[2] = 0
        self.assertEqual(np.ptp(rhs(e,.8)[0]),0)
        self.assertEqual(np.abs(rhs(e,.8)[2]).max(),0)

    def test_frame_shape(self):
        x = simulate(40,"baseline",128,[1,2],seconds=.1)
        self.assertEqual(len(x["sd"]),2)
        self.assertEqual(len(x["fine12"]),2)
        self.assertEqual(len(base64.b64decode(x["first_seed_e_at_start_u8"])),1024)
