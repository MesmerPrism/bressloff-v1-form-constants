import base64
import re
import subprocess
import unittest

from portable_lab import bundle, VIEWER


class PortableTests(unittest.TestCase):
    def test_self_contained_lab(self):
        html=bundle()
        self.assertNotIn('src="',html)
        self.assertNotIn('href="experiments.html"',html)
        self.assertNotIn("private/",html)
        payload=re.search(r'data:application/json;base64,([^"]+)',html)
        self.assertEqual(base64.b64decode(payload.group(1),validate=True),
                         (VIEWER/"laboratory.json").read_bytes())
        scripts=re.findall(r'<script>(.*?)</script>',html,re.S)
        self.assertEqual(len(scripts),3)
        for script in scripts:
            subprocess.run(["node","--check","-"],input=script.encode("utf-8"),check=True)
