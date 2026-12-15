import hashlib
import json
import re
import unittest

from portable_temporal import bundle, ROOT


class TemporalReportTest(unittest.TestCase):
    def test_export(self):
        html = bundle()
        self.assertNotIn("<script src=",html)
        self.assertNotIn("validation.html",html)
        data = json.loads(re.search('id="studyData">(.+?)</script>',html).group(1))
        self.assertEqual(len(data),6)
        self.assertEqual(data[5]["parameters"]["gain"],.1)
        self.assertNotIn("private/",html)
        self.assertNotIn("undefined",data[4]["dataset"])
        self.assertEqual(data[4]["primary"]["peak_hz"],10.25)
        self.assertTrue(all('rel="noopener noreferrer"' in a and 'target="_blank"' in a
                            for a in re.findall('<a href="https?://[^>]+>',html)))

    def test_references(self):
        ref = json.loads((ROOT/"reports/temporal.json").read_bytes())
        for path, digest in ref["sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),digest,path)
        for group in ref["datasets"].values():
            for case in group["curves"].values():
                for curve in case.values():
                    self.assertEqual(len(curve["points"]),len(group["hz"]))
                    self.assertEqual(curve["flips"],0)
                    self.assertLess(curve["max_change"],.002)
        old = json.loads((ROOT/"reports/vhq-growth.json").read_bytes())
        baseline = ref["datasets"]["vhq"]["curves"]["baseline"]["native"]
        for item, rate in zip(baseline["points"],old["predictions"]["coupled"]["rate_per_s"],strict=True):
            self.assertAlmostEqual(item["rate"],rate,places=7)

    def test_no_contrast_claim(self):
        rows = json.loads((ROOT/"reports/temporal-fields.json").read_bytes())["checks"]
        self.assertEqual(len(rows),24)
        for item in rows:
            self.assertEqual(item["resolved"],min(item["sd"])>=.001)
            self.assertEqual(item["resolved"],item["case"]=="constant" or item["hz"]==40)

    def test_selected_gain_thresholds(self):
        study=json.loads((ROOT/"reports/gain-field.json").read_bytes())
        transfer=json.loads((ROOT/"reports/gain-transfer.json").read_bytes())
        self.assertEqual(study["parameters"],transfer["parameters"])
        self.assertEqual(len(study["checks"]),8)
        for item in study["checks"]:
            counts=[sum(x>=study["threshold"] for x in item["sd"][k]) for k in ("2","6")]
            self.assertEqual(counts,[1,3] if item["label"]=="11" else [0,0])
        for row in transfer["datasets"].values():
            self.assertEqual(row["flips"],0)
            self.assertLess(row["max_change"],.000051)
