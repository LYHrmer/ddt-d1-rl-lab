"""Check the post-lock comparisons independently of the published summaries."""
import json
import unittest
from .reef_flex_eval import base,read,digest,matches,summary
from .reef_audit import sign_test


class Diagnostics(unittest.TestCase):
    def test_options(self):
        data=read('counterfactual')
        self.assertEqual(data['weights'],digest())
        failed={g['scene']['name']:g for g in read('regress')['rows'] if not g['runs']['reef']['passed']}
        self.assertEqual(failed.keys(),data['cases'].keys())
        for key,attempts in data['cases'].items():
            g=failed[key]
            k=g['scene']['decision']
            r=g['runs']['reef']
            if k>=len(r['events']):
                self.assertFalse(attempts)
                continue
            self.assertEqual(len(attempts),24)
            self.assertEqual(len({(a['side'],a['profile']%4,a['amplitude']) for a in attempts}),24)
            e=r['events'][k]
            if e['profile'] is not None:
                saved,=[a for a in attempts if a['side']==e['a'] and a['profile']==e['profile'] and
                        a['amplitude']==e['amplitude']]
                self.assertEqual((saved['state'],saved['end']),(r['state'],r['end']))

    def test_restrictions(self):
        combined=[]
        for stage in ('blind','shift'):
            alt=read('ablate_'+stage)
            self.assertEqual(alt['weights'],digest())
            for result,g,f in zip(alt['rows'],read(stage)['rows'],base(stage)['rows'],strict=True):
                self.assertEqual(result['name'],g['scene']['name'])
                for k,r in result['runs'].items():
                    self.assertEqual(r['state']=='collision',bool(result['contacts'][k]))
                    if k in ('reef','sail'):
                        self.assertEqual(r,g['runs'][k])
                        continue
                    self.assertTrue(matches(k,r))
                    if k in result['reused']:
                        src,arm=result['reused'][k]
                        prior={'flex':g,'first':f}[src]
                        self.assertEqual(r,prior['runs'][arm])
                        self.assertEqual(result['contacts'][k],prior['contacts'][arm])
                    for e in r['events']:
                        j=e['profile']
                        if j is None:
                            continue
                        if k=='tight':
                            self.assertEqual(e['amplitude'],.285)
                        if k=='gate':
                            self.assertEqual(j&2,0)
                        if k=='speed':
                            self.assertEqual(j&1,0)
            combined.extend(alt['rows'])
        result=read('ablation')
        self.assertEqual(result['summary'],json.loads(json.dumps(summary(combined))))
        for k in result['summary']:
            self.assertEqual(result['p'][k],sign_test(combined,k))


if __name__=='__main__':
    unittest.main()
