"""Post-evaluation decision audit. Do not infer authority from nonzero network outputs."""
from collections import Counter,defaultdict
from .pivot_eval import check,read,save
from .span_review import missed,type_of


def audit(rows):
    margins=[]
    changes=[]
    episodes=[]
    q=[]
    approaches=Counter()
    reasons=Counter()
    lost=[]
    for row in rows:
        r=row['runs']['pivot']
        name=row['scene']['name']
        sequence=defaultdict(list)
        for v in r['effects']:
            if v['stage']=='brake':
                q.append(tuple(v['q']))
                approaches[v['index']]+=1
            else:
                margins.append(v['margin'])
                sequence[v['anchor']].append(v)
        for k,g in sequence.items():
            stages={u['stage'] for u in g}
            changes.append(dict(name=name,anchor=k,kind='first' if 'load' in stages else 'next',
                held=all(v['gate']==0 for v in g),both=len(set(v['gate']>0 for v in g))>1,
                variation=len(set(v['gate'] for v in g))>1,positive=all(v['margin']>0 for v in g)))
        if r['brake']:reasons[r['reason']]+=1
        if r.get('stopTrace'):episodes.append(name)
        if missed(r):
            steps=[v for v in r['effects'] if v['stage']!='brake']
            lost.append(dict(name=name,cause=r['reason'],part=type_of(r),contact=r['contacts'][0],
                latest=steps[-1] if steps else None,
                choices=[v['index'] for v in r['effects'] if v['stage']=='brake']))
    def intervals(key):
        group=[r for r in changes if key=='all' or r['kind']==key]
        return dict(n=len(group),**{f:sum(v[f] for v in group) for f in ('held','both','variation','positive')})
    return dict(n=len(rows),requests=len(margins),minMargin=min(margins,default=None),
        nonpositive=sum(m<=0 for m in margins),intervals={k:intervals(k) for k in ('all','first','next')},
        choices=[approaches[i] for i in range(3)],distinct=len(set(q)),mostCommon=Counter(q).most_common(1),
        causes=reasons,learnedStop=episodes,misses=lost)


def main():
    check()
    rows={k:read(k)['rows'] for k in ('test','stress','archive','brake','pair_stop')}
    rows['all']=rows['test']+rows['stress']
    result={k:audit(v) for k,v in rows.items()}
    for k,v in result.items():
        print(k,v['n'],v['requests'],v['minMargin'],v['intervals']['all'],v['choices'],v['distinct'],v['causes'])
    save('decisions',result)


if __name__=='__main__':main()
