from pathlib import Path
import tempfile
import unittest

from .mixed_eval import write_csv
from .split_guard import retry_starts


class GuardTests(unittest.TestCase):
    def test_include_both_failed_directions_once_per_approach(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'train').mkdir()
            row = dict(band='low',seed=43,speed=.46,x=.04,active=0)
            write_csv(root/'train/sampled.csv',[row,row,row|dict(active=1,x=.2),
                                               row|dict(active=1,seed=42),row|dict(seed=42)])
            self.assertEqual(retry_starts(root),[('low',43,.46,.04),('low',42,.46,.04)])
