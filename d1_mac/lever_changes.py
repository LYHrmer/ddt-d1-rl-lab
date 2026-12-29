"""Post-hoc action changes and comparison of warning coverage with Span."""
from .lever_eval import check,read,save,ARMS
from .span_review import detection,missed


def trace(a):
    return [v['index'] for v in a['effects'] if v['stage']=='load']


def audit():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    variation={}
    for k in ARMS:
        if k in ('span','old_rule'):continue
        changed=[]
        for r in rows:
            a,b=r['runs']['lever'],r['runs'][k]
            if trace(a)!=trace(b):
                changed.append(dict(name=r['scene']['name'],lever=trace(a),other=trace(b),
                                    win=a['fast'] and not b['fast'],loss=b['fast'] and not a['fast']))
        variation[k]=changed
    stops=[]
    misses=[]
    for r in rows:
        v=r['runs']
        m=v['lever']
        if m['state']=='veto':
            stops.append(dict(name=r['scene']['name'],reason=m['reason'],noStop=v['no_stop']['fast'],
                              other=[k for k in ARMS if v[k]['fast']]))
        if missed(m):
            misses.append(dict(name=r['scene']['name'],reason=m['reason'],hit=m['contacts'],
                               launches=len(m['actions']),brake=m['brake'],span=v['span']['state']))
    save('changes',dict(variation=variation,spanNew=detection(rows),spanOld=detection(read('archive')['rows']),
                        stops=stops,untriggered=misses))


if __name__=='__main__':audit()
