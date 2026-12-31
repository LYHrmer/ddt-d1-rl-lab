"""Matched evaluation of later obstacle outcomes after a first-hop-only motor swap."""
from .forge_eval import read,save,check
from .span_review import missed

def passed(r,i):
    rail=r['rails'][i]
    return bool(rail.get('over') and rail['airAtCentre'] and rail['air']>100 and
                rail['gap']>0 and rail['speed']>=1.8 and not any(k==i for k,name in r['contacts']))

def link():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    pairs=[]
    for row in rows:
        if len(row['scene']['sequence'])<2:continue
        a,b=[row['runs'][k] for k in ('forge','late_motor')]
        assert bool(a['actions'])==bool(b['actions'])
        if a['actions']:
            for key in ('t','dist','target','speed'):
                assert a['actions'][0][key]==b['actions'][0][key]
        pairs.append(dict(name=row['scene']['name'],first=[passed(t,0) for t in (a,b)],
            second=[passed(t,1) for t in (a,b)],fast=[a['fast'],b['fast']],
            missed=[missed(a),missed(b)],contact=[a['contacts'],b['contacts']]))
    common=[p for p in pairs if all(p['first'])]
    def counts(group,k):
        return dict(both=sum(all(p[k]) for p in group),neither=sum(not any(p[k]) for p in group),
                    gain=[p['name'] for p in group if p[k]==[True,False]],
                    loss=[p['name'] for p in group if p[k]==[False,True]])
    summary=dict(total=len(pairs),common=len(common),first=counts(pairs,'first'),
                 second=counts(common,'second'),subsequentRoute=counts(common,'fast'),all=counts(pairs,'fast'))
    save('link',dict(summary=summary,rows=pairs))
    print('first-only intervention',len(common),len(summary['second']['gain']),len(summary['second']['loss']))
if __name__=='__main__':link()
