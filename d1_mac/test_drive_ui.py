"""Drive UI packaging and HTTP/wasm separation."""
import base64
import gzip
import json
import re
import unittest

from .drive_ui import page


class DrivePageTests(unittest.TestCase):
    def unpack(self,wasm):
        raw = page(wasm)
        self.assertIsInstance(raw,bytes)
        self.assertNotIn(b'/Users/',raw)
        self.assertNotIn(b'__D1_',raw)
        self.assertNotIn(b'__THREE_',raw)
        self.assertIn(b'WebGLRenderer',raw)
        self.assertIn(b'./drive_adapter.js',raw)
        meta = json.loads(re.search(rb'const meta=(.+);',raw)[1])
        compressed = re.search(rb"const payload='([^']+)';",raw)[1]
        return meta,gzip.decompress(base64.b64decode(compressed,validate=True))

    def test_static_no_vendor_geometry(self):
        meta,data = self.unpack(True)
        self.assertTrue(meta['wasm'])
        self.assertFalse(meta['parts'])
        self.assertFalse(meta['meshes'])
        self.assertFalse(data)

    def test_local_model_and_bracket(self):
        meta,data = self.unpack(False)
        self.assertFalse(meta['wasm'])
        self.assertEqual(len(meta['parts']),36)
        self.assertIn('d435_adapter',{p['body'] for p in meta['parts']})
        self.assertEqual(len(data),sum(12*(m['vertices']+m['triangles']) for m in meta['meshes']))


if __name__=='__main__':
    unittest.main()
