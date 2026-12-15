import json
import unittest

from neuralfield_inventory import ARCHIVE, PIN, ROOT, inventory, literals, parse_presets


class StaticAuditTests(unittest.TestCase):
    def test_literal_reader_rejects_expressions_and_duplicate_keys(self):
        self.assertEqual(literals('f=8; Amp=.7; waveform="square";'),
                         {"f": 8., "Amp": .7, "waveform": "square"})
        for case in ("f=sin(0)", "Amp=.1;Amp=1", "f=1;call()", "f=1e999",
                     "text='foo'", "f=2+2"):
            with self.assertRaises(ValueError):
                literals(case)

    def test_inactive_examples_excluded(self):
        text = "//['ignored','f=8;']\npresets=[\n['a',\n'f=0;'],\n]\n"
        self.assertEqual(parse_presets(text), [{"label": "a", "line": 3, "values": {"f": 0.}}])
        with self.assertRaises(ValueError):
            parse_presets(text.replace("'f=0;'", "run()"))

    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT/"reports/neuralfield-inventory.json").read_bytes())

    def test_scope_and_migration_provenance(self):
        report = self.report
        self.assertFalse(report["external_code_executed"])
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(len(report["pages"]), 116)
        self.assertEqual(sum(report["directories"].values()), 116)
        self.assertEqual(report["file_count"], 201)
        self.assertEqual(report["gpu_files_identical_in_migration"], 34)
        self.assertEqual(len(report["migration_additions"]), 4)
        self.assertTrue(all(PIN in page["url"] for page in report["pages"]))

    def test_presets_separate_drive_initialization_and_noise(self):
        demos = self.report["demos"]
        self.assertEqual([len(demos[k]["presets"]) for k in ("v12c", "v18", "v19", "v20", "v21")],
                         [35, 42, 1, 42, 42])
        self.assertEqual(demos["v18"]["presets"][0]["values"]["f"], 0.)
        self.assertEqual(demos["v18"]["presets"][2]["values"]["stripes"], 8.)
        self.assertEqual(demos["v12c"]["presets"][0]["values"]["f"], 8.)
        for key in ("v12c", "v18"):
            item, = [p for p in demos[key]["presets"] if p["label"] == "Beautiful_Chaos"]
            self.assertEqual(item["values"]["Amp"], 0.)
            self.assertGreater(item["values"]["Ne"], 0.)
        cpu = self.report["cpu_controls"]
        self.assertEqual(cpu["cpu/old/flicker_publish.html"][3]["values"]["Amp"], 0.)
        ctrl = cpu["cpu/wilson_cowan/wilson_cowan_cpu_adapt.html"][0]
        self.assertEqual(ctrl["initialization"], "perturbhomogeneous")

    @unittest.skipUnless(ARCHIVE.is_file(), "Optional author archive unavailable")
    def test_rebuild_from_pinned_archive(self):
        self.assertEqual(self.report, inventory(ARCHIVE))
