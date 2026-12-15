"""Cross-check full JavaScript fields with the Python FFT reference, writing no outputs."""
from pathlib import Path
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))

import bressloff_emergence as e
import numpy as np


def compare():
    # Keep one shared input for both implementations. At every step the JS
    # midpoint and state are rounded to single precision, unlike this FFT.
    script = """
        const M=require('./model.js');
        const launch=M.initial('noise',93);
        const runs=[0,60].map(aperture=>{
            let u=launch;
            for(let k=0;k<8;k++) u=M.step(u,{gain:1.027,dt:.33,drive:0,aperture});
            return Array.from(u);
        });
        console.log(JSON.stringify({initial:Array.from(launch),runs}));
    """
    raw = subprocess.run(["node", "-e", script], cwd=HERE, capture_output=True,
                         check=True, text=True)
    data = json.loads(raw.stdout)
    shape = 32, 32, 16

    def unpack(field):
        return np.asarray(field).reshape(shape).transpose(1, 0, 2)

    for label, half_width, js in zip(("odd", "even"), (0, 60), data["runs"], strict=True):
        # The reference's odd switch selects zero aperture only. No parity
        # constraint is imposed on the 16-component time-dependent field.
        params = dict(n=32, m=16, critical_q=.25, angle=90, cells=1, scale=1.,
                      kernel="finite", kind=label)
        op = e.build(params)
        u = unpack(data["initial"])[None]
        for _ in range(8):
            u = e.step(u, op, 1.027, .33, .01)
        ref = u[0]
        diff = unpack(js) - ref
        maximum = float(abs(diff).max())
        relative = float(np.linalg.norm(diff) / np.linalg.norm(ref))
        print(f"half-width {half_width:2}  max abs {maximum:.4e}  relative L2 {relative:.4e}")
        if not (maximum < 1.e-8 and relative < 1.e-5):
            raise ArithmeticError("JavaScript and reference FFT disagree")


if __name__ == "__main__":
    compare()
