"""Every first contact and late failure relative to sealed parents, without discarding ties."""
from collections import Counter
import numpy as np
from .forge_eval import read,save,check,ARMS
from .span_review import missed
from .axis_eval import compare
from .span_stop import stopped

def kind(r):
    if r['contacts']:
        part=r['contacts'][0][1]
        if part[:2] in ('RL','RR','FL','FR'):
            return ('rear' if part[0]=='R' else 'front')+part[2:]
        return part
    return 'success' if r['fast'] else r['state']

def pair(rows,ref):
    events=[]
    matrix=Counter()
    for case in rows:
        a,b=[case['runs'][k] for k in (ref,'forge')]
        x,y=kind(a),kind(b)
        matrix[x+' -> '+y]+=1
        if y==x=='success':continue
        events.append(dict(name=case['scene']['name'],before=x,now=y,
            beforeContact=a['contacts'],nowContact=b['contacts'],omission=[missed(a),missed(b)],
            reasons=[a['reason'],b['reason']],launches=[len(a['actions']),len(b['actions'])]))
    return dict(transitions=matrix,events=events)

def counts(rows,arm):
    items=[row['runs'][arm] for row in rows]
    return dict(n=len(items),first=Counter(kind(a) for a in items),
        missed=Counter(str(a['reason']) for a in items if missed(a)),
        byRail=Counter(str(a['contacts'][0][0]+1) for a in items if a['contacts']),
        launched=sum(len(r['actions']) for r in items))

def review():
    check()
    stress=read('stress')['rows']
    rows=read('test')['rows']+stress
    groups=dict(all=rows,low=[r for r in stress if r['scene']['speed']<=1.94],
                high=[r for r in stress if r['scene']['speed']>=2.235],
                repeat=[r for r in rows if len(r['scene']['sequence'])>1])
    risks={key:{a:counts(z,a) for a in ARMS} for key,z in groups.items()}
    changes={a:pair(rows,a) for a in ('echo','direct','rule','nova','no_carry','no_power','late_motor','no_motor','no_drive','no_forecast','first_stage')}
    historical={}
    from .echo_data import read as old
    for group,names in dict(archive=['test','stress'],regression=['archive','regression'],
                            old_brake=['old_brake','brake'],old_pair_stop=['old_pair_stop','pair_stop']).items():
        before=[r for key in names for r in old(key)['rows']]
        now=read(group)['rows']
        allrows=[]
        for p,q in zip(before,now,strict=True):
            assert p['scene']==q['scene']
            def passed(r,arm):
                if group.startswith('old'):return stopped(r,arm,group.endswith('pair_stop'))
                return r['runs'][arm]['fast']
            allrows.append((p['scene']['name'],passed(p,'echo'),passed(q,'forge')))
        historical[group]=dict(n=len(allrows),echo=sum(a for _,a,b in allrows),forge=sum(b for _,a,b in allrows),
            gain=[s for s,a,b in allrows if b and not a],loss=[s for s,a,b in allrows if a and not b])
    save('risk',dict(risks=risks,changes=changes,historical=historical))
    print('risk',[(k,v['forge'],v['echo']) for k,v in historical.items()])

if __name__=='__main__':review()
