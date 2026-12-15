import base64
import tempfile
import unittest
from pathlib import Path

from extract_bressloff_source_profiles import Image, normalize_entry


class ProfileTest(unittest.TestCase):
    def test_mask_is_square_and_not_published_as_reviewed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.png"
            Image.new("L", (20, 10), 255).save(path)
            row = normalize_entry(path, {"preset_id": "test", "source_image_path": str(path)}, 16, 24)
            self.assertEqual((row["width"], row["height"]), (192, 192))
            self.assertEqual(row["crop_qa_status"], "unreviewed")
            mask = base64.b64decode(row["binary_mask"])
            self.assertEqual(set(mask), {0, 255})
            self.assertAlmostEqual(row["active_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()
