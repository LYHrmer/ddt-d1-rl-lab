"""Primary combined and regression comparisons after both policy locks."""
from collections import Counter
from .reef_flex_eval import read,ROOT,digest,save,base
from .reef_audit import sign_test
from .reef_eval import summary


def actions(rows,arm):
    selected=[e for g in rows for e in g['runs'][arm]['events'] if e.get('profile') is not None]
    return dict(profiles=Counter(e['profile'] for e in selected),
                amplitudes=Counter(str(e['amplitude']) for e in selected),
                near=sum(e['profile']%4<2 for e in selected),
                slow=sum(e['profile']%2==0 for e in selected))


def report():
    snapshot=digest()
    assert snapshot==read('lock')
    findings={}
    failures={}
    for stage in ('history','legacy','regress','dev','blind','shift'):
        d=read(stage)
        assert snapshot==d['weights']
        rows=d['rows']
        findings[stage]=dict(n=len(rows),reused=sum(len(g['reused']) for g in rows),**actions(rows,'reef'))
        failures[stage]=[dict(name=r['name'],arm=arm,state=r['state'],end=r['end'],choices=r['options'],
                              contacts=g['contacts'][arm]) for g in rows for arm,r in g['runs'].items() if not r['passed']]
    cases=read('regress')['rows']
    for tag,condition in [
        ('all',lambda g:True),('camera',lambda g:g['contacts']['sail'][0]['link']=='d435'),
        ('wall',lambda g:g['contacts']['sail'][0]['kind']=='wall')]:
        subset=[g for g in cases if not g['runs']['sail']['passed'] and condition(g)]
        findings['regress'][tag]=dict(n=len(subset),recovered=sum(g['runs']['reef']['passed'] for g in subset))
    findings['regress']['lost']=[g['scene']['name'] for g in cases
                                 if g['runs']['sail']['passed'] and not g['runs']['reef']['passed']]
    combined=read('blind')['rows']+read('shift')['rows']
    findings['combined']=actions(combined,'reef')
    findings['combined']['p']={k:sign_test(combined,k) for k in combined[0]['runs']}
    # Legacy samples from two older studies reuse a few names. Preserve the
    # first archive and issue corrected derived contact statistics separately.
    legacy=base('legacy')['rows']
    stale=[g['scene']['name'] for g in legacy if g['contacts']['sail'] and g['runs']['sail']['passed']]
    for g in legacy:
        if g['runs']['sail']['passed']:
            g['contacts']['sail']=[]
    save(ROOT/'legacy_correction.json',dict(stale=stale,summary=summary(legacy)))
    save(ROOT/'failures.json',failures)
    save(ROOT/'audit.json',findings)
    print(findings['regress'],findings['combined'])


if __name__=='__main__':
    report()
