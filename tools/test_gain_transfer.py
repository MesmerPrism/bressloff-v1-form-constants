import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.special import expit
from coupled_growth import operators
from gain_field import select
from gain_transfer import rate
from temporal import compile_solver, drive, ROOT


def direct(hz,n,params,mode):
    k,ge,gi,h2=operators()
    idx=np.flatnonzero(np.all(k==mode,axis=1))[0]
    h=np.sqrt(h2[idx])
    p=params["tonic"]+params["drive"]/.8*drive(hz,n,"baseline","native")
    dt=1000/(hz*n)
    u=np.r_[.2,.2,np.zeros(9)]
    def inc(z,y):
        e,i=z[:2]
        a,b=expit(10*e-8.5*i-2+y),expit(12*e-3*i-3.5)
        da,db=a*(1-a),b*(1-b)
        J=np.array([[(10*ge[idx]*da-1)/10,-8.5*gi[idx]*da/10,params["gain"]*h*da/10],
                    [12*ge[idx]*db/20,(-3*gi[idx]*db-1)/20,0],
                    [h*ge[idx]/12,0,-1/12]])
        return np.r_[(a-e)/10,(b-i)/20,(J@z[2:].reshape(3,3)).ravel()]
    for j in range(6*hz*n):
        if j==2*hz*n:
            u[2:]=np.eye(3).ravel()
        i=2*(j%n)
        a=inc(u,p[i])
        b=inc(u+.5*dt*a,p[i+1])
        c=inc(u+.5*dt*b,p[i+1])
        d=inc(u+dt*c,p[(i+2)%len(p)])
        u+=dt/6*(a+2*b+2*c+d)
    return np.log(np.linalg.norm(u[2:].reshape(3,3),2))/4


class TransferTest(unittest.TestCase):
    def test_selection_and_coordinates(self):
        params=select(json.loads((ROOT/"reports/gain-window.json").read_bytes()))
        self.assertEqual(params,dict(index=184,drive=.45,tonic=.05,gain=.1))
        with tempfile.TemporaryDirectory() as tmp:
            solver=compile_solver(Path(tmp))
            y=rate(solver,11,128,params,None)
            self.assertAlmostEqual(y["rate"],direct(11,128,params,y["mode"]),places=8)
            with self.assertRaises(ValueError):
                rate(solver,11,128,dict(params,gain=0),None)

    def test_reject_unresolved(self):
        data=json.loads((ROOT/"reports/gain-window.json").read_bytes())
        for row in data["trials"][0]:
            row["tests"]["constant"]["rate_per_s"]=None
        with self.assertRaises(ValueError):
            select(data)
