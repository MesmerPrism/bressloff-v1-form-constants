import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import bressloff_bandwidth_stability as study
import numpy as np


class BandwidthStabilityTests(unittest.TestCase):
    def test_control_uses_archived_117_cutoff(self):
        baseline = study.baseline()
        self.assertEqual((baseline["n"], baseline["p"]), (117, 351))
        self.assertEqual(baseline["name"], "cutoff")
        self.assertAlmostEqual(baseline["even"]["rate"], -.00155535650324, places=12)

    def test_compare_decay_magnitudes(self):
        base = study.baseline()
        rate = base["even"]["rate"]
        row = dict(base, even=dict(base["even"], rate=.99*rate))
        comparison = study.compare(base, row)
        self.assertAlmostEqual(comparison["even_rate_change"], -.01*rate)
        self.assertAlmostEqual(comparison["decay_relative_change"], -.01)
        row["even"].update(rate=0., sign="unresolved")
        self.assertIsNone(study.compare(base, row)["decay_relative_change"])

    def test_loader_accepts_folder_or_zip(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            array = np.arange(10.)
            path = root/"n135-m48-p405.npy"
            np.save(path, array, allow_pickle=False)
            archive = root/"test.zip"
            with ZipFile(archive, "w") as z:
                z.write(path, path.name)
            for source in (root, archive):
                np.testing.assert_array_equal(study.load_state(source), array)

    def test_reject_stale_control(self):
        row = study.baseline()
        stale = dict(row["field"], ratio=1.)
        with self.assertRaises(ValueError):
            study.spectral.check_reference(row["field"], stale)

    def test_archived_evidence(self):
        path = study.b.ROOT/"reports/bressloff-bandwidth-stability.json"
        data = json.loads(path.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        baseline, extended = data["rows"]
        self.assertEqual(study.baseline(), baseline)
        self.assertEqual(study.report(extended), data)
        self.assertEqual((extended["n"], data["m"], extended["p"]), (135, 48, 405))
        study.spectral.check_reference(extended["field"], study.reference())
        for row in data["rows"]:
            self.assertLess(row["field"]["residual"], 5.e-12)
            self.assertEqual(len(row["full"]), 3)
            self.assertLess(row["even"]["translation_share"], 1.e-12)
            self.assertEqual(row["even"]["sign"], "negative")
            self.assertAlmostEqual(row["full"][2]["rate"], row["even"]["rate"], places=10)
            for shift in row["full"][:2]:
                self.assertEqual(shift["sign"], "unresolved")
                self.assertGreater(shift["translation_share"], .999999)
            for mode in row["full"]+[row["even"]]:
                self.assertEqual(study.spectral.sign(mode), mode["sign"])
                self.assertLess(mode["finite_difference_residual"], 1.e-8)
                self.assertLess(mode["eigen_residual"], 1.e-9)
                self.assertLess(mode["lift_error"], 1.e-8)
