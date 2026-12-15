import unittest

import numpy as np

import bressloff_angular_defect as angular
import bressloff_rank_reduction as reduction


class RankTests(unittest.TestCase):
    def test_exact_angular_intervals_contain_direct_matrix(self):
        rows = reduction.local_bounds()
        for m in (48, 96):
            harmonics = np.fft.fft(angular.physical_local(m)[0]).real
            for k, (lo, hi) in enumerate(rows):
                self.assertLess(float(lo)-1.e-13, harmonics[k])
                self.assertLess(harmonics[k], float(hi)+1.e-13)
            self.assertLess(max(abs(harmonics[4:-3])), .633)

    def test_finite_mask_direction_and_norm(self):
        for m in (48, 51, 96, 192):
            theta = np.pi*np.arange(m)/m
            for center in np.linspace(.001, np.pi-.001, 71):
                delta = (theta-center+np.pi/2) % np.pi - np.pi/2
                for shift in (-.35, -.05, 0., .18):
                    mask = abs((delta-shift+np.pi/2)%np.pi-np.pi/2)<np.pi/3
                    v = np.stack((np.cos(2*delta),np.sin(2*delta)), axis=1)*np.sqrt(2/m)
                    compression = v.T @ (mask[:,None]*v)
                    self.assertLess(np.linalg.eigvalsh(compression)[1], .805)
                    self.assertLessEqual(compression[0,0], 2/3-.137+8*.139*(abs(np.sin(shift))+.033)**2)

    def test_direct_aperture_and_spectral_bounds(self):
        from scipy.special import roots_legendre
        t, w = roots_legendre(960)
        for m in (48,96):
            local = angular.physical_local(m)
            for radius in (20., 24., 28.999, 29., 48.):
                for phi in (.02,.47,1.3):
                    d = np.pi*np.arange(m)/m-phi
                    x = radius*np.sin(d[:,None]+np.pi*t/3)
                    diagonal = .1*(np.exp(-.5*x*x)-np.exp(-4.5*x*x)) @ w
                    self.assertLess(max(diagonal), float(reduction.tail(reduction.F(str(radius)))))
                    u = np.sqrt(2/m)*np.cos(2*d)
                    self.assertLess(u @ (diagonal*u), .541*float(reduction.tail(reduction.F(str(radius)))))
                    c = .9999*np.eye(m)-.995394*(local+np.diag(diagonal))
                    if radius < 29:
                        q = np.linalg.qr(np.sin(2*d)[:,None], mode="complete")[0][:,1:]
                        c = q.T @ c @ q
                    self.assertGreater(np.linalg.eigvalsh(c)[0], .00005)

    def test_shifted_lattice_count(self):
        a,b = np.mgrid[-40:41,-40:41]
        for r in (20,29):
            n = reduction.disk_limit(r)
            for x,y in ((0,0),(.5,.5),(.1,-.4),(.42,.335)):
                self.assertLessEqual(np.sum(1.0036**2*((a+x)**2+(b+y)**2-(a+x)*(b+y))<r**2), n)
        self.assertLess(reduction.run()["dimension_limit"], 5000)
        with self.assertRaises(ValueError):
            reduction.tail(19)


if __name__ == "__main__":
    unittest.main()
