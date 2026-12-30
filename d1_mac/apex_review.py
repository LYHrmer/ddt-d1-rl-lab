"""Paired diagnostics on sealed trials. Never feeds any controller."""
from collections import Counter
import numpy as np
from .apex_eval import read,save,check,ARMS,describe
from .kite_review import outcomes
from .span_review import missed
from .axis_eval import compare

def transfer(rows,ref):
    cases={'recovered':[],'lost':[]}
    for row in rows:
        a,b=row['runs'][ref],row['runs']['apex']
        if a['fast']==b['fast']:continue
        cases['recovered' if b['fast'] else 'lost'].append(dict(name=row['scene']['name'],
              before=[a['state'],a['reason'],a['contacts']],after=[b['state'],b['reason'],b['contacts']]))
    return cases

def reached(r):
    rail=r['rails'][0]
    return bool(rail.get('over') and not any(k==0 for k,name in r['contacts']) and
                rail['airAtCentre'] and rail['air']>100 and rail['gap']>0 and rail['speed']>=1.8)

def gaps(rows,ref):
    pairs=[(r['runs']['apex'],r['runs'][ref]) for r in rows]
    complete=[(a,b) for a,b in pairs if reached(a) and reached(b)]
    out=dict(primary=sum(reached(a) for a,b in pairs),reference=sum(reached(b) for a,b in pairs),
             common=len(complete))
    for j,n in enumerate(('front','rear','frontCalf','rearCalf')):
        if not complete:continue
        a,b=map(np.array,zip(*[(a['bodyMin'][0][j]*1000,b['bodyMin'][0][j]*1000) for a,b in complete]))
        m=compare(a,b)
        out[n]=dict(m,apex=m.pop('axis'),medianGain=float(np.median(a-b)),larger=sum(a>b),smaller=sum(a<b),
                    p10=np.percentile([a,b],10,axis=1).tolist())
    return out

def timing(rows,ref):
    moves=[]
    statuses=Counter()
    for row in rows:
        a,b=(row['runs'][k] for k in ('apex',ref))
        def air(k):
            spans=row['audit'][k]['flight']
            return spans[0] if spans else None
        u,v=air('apex'),air(ref)
        statuses[('lift' if u else 'missing')+'/'+('lift' if v else 'missing')]+=1
        if u and v:
            moves.append(dict(scene=row['scene']['name'],lift=(u[0]-v[0])*2,
                trigger=round(1000*(a['actions'][0]['t']-b['actions'][0]['t'])),duration=(u[1]-v[1])*2))
    diff=[g['lift'] for g in moves]
    return dict(statuses=statuses,events=moves,earlier=sum(t<0 for t in diff),later=sum(t>0 for t in diff),
          same=diff.count(0),triggerChanges=sum(g['trigger']!=0 for g in moves),
          meanAbs=np.mean(np.abs(diff)) if diff else None,range=[min(diff),max(diff)] if diff else None)

def group(rows):
    refs=('kite','direct','rule','vista','fixed','no_launch','no_rear','option_mean')
    choices=np.array([d[1] for r in rows for d in r['runs']['apex']['decisions']])
    return dict(outcomes={m:outcomes(rows,m) for m in ARMS},
                pairs={m:transfer(rows,m) for m in refs},
                clearance={m:gaps(rows,m) for m in refs},
                ms={m:timing(rows,m) for m in refs},
                commands=dict(n=len(choices),mean=choices.mean(0).tolist(),sd=choices.std(0).tolist(),
                    p=np.percentile(choices,[5,50,95],axis=0).tolist()))

def main():
    check()
    stress=read('stress')['rows']
    low=[r for r in stress if 1.86<=r['scene']['speed']<=1.94]
    high=[r for r in stress if r['scene']['speed']>=2.235]
    assert len(low)==len(high)==64
    rows=read('test')['rows']+stress
    old=read('archive')['rows']
    oldslow=[r for r in old if r['scene']['speed']<=1.94 and 'stress' in r['scene']['name']]
    def history(v):
        return dict(stats={k:outcomes(v,k) for k in ('kite','apex')},transfer=transfer(v,'kite'),
                    gap=gaps(v,'kite'))
    previous=[r for r in old if missed(r['runs']['kite'])]
    oldrear=[r for r in old if r['runs']['kite']['contacts'] and r['runs']['kite']['contacts'][0][1] in ('RL_foot','RR_foot')]
    audit=[row['audit']['apex']['servo'] for row in rows]
    usage={k:sum(o[k] for o in audit) for k in ('active','materialTicks')}
    save('review',dict(all=group(rows),low=group(low),high=group(high),history=history(old),
      oldSlow=history(oldslow),missed=history(previous),oldRear=history(oldrear),servo=usage))
    print('review',usage,flush=True)

if __name__=='__main__':main()
