"""Guard workload comparability and the matching rule for velocity and clearance."""
import json
from pathlib import Path
import tempfile
import unittest

from . import efficient_plot as score


def group(n):
    def arm():
        return {'active_pass':n,score.HIT:n,score.STRICT:n-1,
                score.ERROR:dict(valid=n,mean=.86),
                'rear2_edge_mm':dict(valid=n,mean=29.44),
                'rear3_edge_mm':dict(valid=n,mean=23.55)}
    return dict(trials=n,shared_hit=n,before=arm(),after=arm())


def example():
    timings = [dict(label=label,scope=scope,before_s=a,after_s=b,before_n=n,after_n=m)
               for label,scope,a,b,n,m in [('等量训练','equal',6.,4.,48,48),
                                           ('等量评估','equal',4.,5.,48,48),
                                           ('策略训练','workflow',90.,30.,960,256),
                                           ('配对评估','workflow',120.,60.,960,492)]]
    scores = {name:{k:dict(group(n),bands={'fast':group(n//4)}) for k,_ in score.SUITES}
              for name,n in [('common',96),('fresh',24)]}
    return dict(timings=timings,scores=scores)


class ScorecardTests(unittest.TestCase):
    def test_speedup_and_savings_are_distinct(self):
        report = example()
        rows = list(score.timing_rows(report))
        self.assertEqual(rows[0][1],1.5)
        self.assertAlmostEqual(rows[0][2],100./3)
        self.assertEqual(rows[1][1:],(.8,-25.))
        self.assertEqual(rows[2][1],3.)
        report['timings'][0]['after_n'] -= 1
        with self.assertRaises(ValueError):
            list(score.timing_rows(report))
        for duration in (0.,float('nan'),float('inf'),None):
            report = example()
            report['timings'][3]['after_s'] = duration
            with self.assertRaises(ValueError):
                list(score.timing_rows(report))

    def test_reject_unmatched_measurements(self):
        report = example()
        metrics = report['scores']['fresh']['sensor']
        metrics['bands']['fast']['after']['rear3_edge_mm']['valid'] -= 1
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            list(score.score_rows(report))
        report = example()
        report['scores']['common']['depth']['before'][score.HIT] = 0
        with self.assertRaisesRegex(ValueError,'Inconsistent'):
            list(score.score_rows(report))

    def test_report_to_png_including_empty_fast_overlap(self):
        report = example()
        g = report['scores']['fresh']['terrain']
        fast = g['bands']['fast']
        fast['shared_hit'] = g['shared_hit'] = 0
        for m in (fast,g):
            for key in (score.HIT,score.STRICT):
                m['before'][key] = 0
            for mode in score.MODES:
                for key in (score.ERROR,'rear2_edge_mm','rear3_edge_mm'):
                    m[mode][key] = dict(mean=None,valid=0)
        rows = list(score.score_rows(report))
        self.assertEqual(sum(r[2] for r in rows),600)
        self.assertEqual(rows[-2][-1][-1],(None,None))
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            (out/'report.json').write_text(json.dumps(report))
            self.assertEqual(score.plot(out),out/'efficient.png')
            self.assertEqual((out/'efficient.png').read_bytes()[:8],b'\x89PNG\r\n\x1a\n')


if __name__=='__main__':
    unittest.main()
