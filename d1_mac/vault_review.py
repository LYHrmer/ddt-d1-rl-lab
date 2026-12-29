"""Post-selection descriptive audit. All inputs are sealed result files."""
from collections import Counter
from .vault_eval import read,save,previous,digest,ARMS


def contacts(result):
    if not result['contacts']:return None
    name=result['contacts'][0][1]
    if name in ('RL_foot','RR_foot'):return 'rear'
    if name in ('FL_foot','FR_foot'):return 'front'
    return name


def resolved(row,index):
    # A later failure is not a successful route. To count partial clearance,
    # also require that the complete robot has travelled well beyond this bar.
    scene=row['scene']
    r=row['runs']['vault']
    rail=r['rails'][index]
    far=scene['sequence'][index]['x']
    if scene['motions']:far+=scene['motions'][index][1]
    return bool(r['end']['x']>far+1.05 and rail.get('over') and rail.get('airAtCentre')
                and rail['speed']>=1.8 and rail['air']>100 and rail['gap']>0.
                and not any(k==index for k,part in r['contacts']))


def review():
    assert digest()==read('lock')
    old=read('archive')['rows']
    records=[]
    for row in old:
        k,v=row['runs']['keel'],row['runs']['vault']
        if contacts(k)!='rear':continue
        index,body=k['contacts'][0]
        event=v['actions'][index] if index<len(v['actions']) else {}
        rail=v['rails'][index]
        rear=event.get('extendRear')
        front=event.get('extendFront')
        records.append(dict(name=row['scene']['name'],index=index,body=body,
            resolved=resolved(row,index),route=v['fast'],state=v['state'],
            hit=v['contacts'],reason=v['reason'],gap=rail['gap'],
            planned=event.get('gaps'),revised=event.get('revised'),
            rearMinusFrontMs=(rear-front)*20 if rear is not None and front is not None else None))
    assert len(records)==16
    outcomes={}
    groups={}
    for label in ('test','stress','all','archive'):
        rows=read(label)['rows'] if label!='all' else read('test')['rows']+read('stress')['rows']
        groups[label]={}
        for mode in rows[0]['runs']:
            runs=[g['runs'][mode] for g in rows]
            outcomes.setdefault(label,{})[mode]=dict(states=Counter(r['state'] for r in runs),
                first=Counter(contacts(r) for r in runs if r['contacts']),
                veto=Counter(r['reason'] for r in runs if r['state']=='veto'))
            for key in ('single','triple','chain','rough'):
                batch=[r for r,g in zip(runs,rows) if g['scene']['group']==key]
                groups[label].setdefault(key,{})[mode]=[sum(r['fast'] for r in batch),len(batch)]
    regression=read('regression')['rows']
    earlier=previous.read('regression')['rows']
    rec={}
    for name,rows,refs in [('keel',old,old),('axis',regression[:96],earlier[:96]),
                           ('flux',regression[96:192],earlier[96:192]),
                           ('pulse',regression[192:],earlier[192:])]:
        assert all(g['scene']==r['scene'] for g,r in zip(rows,refs,strict=True))
        q=rec[name]=dict(n=len(rows),keel=0,vault=0,lost=[],gained=[])
        for g,r in zip(rows,refs):
            a,b=g['runs']['vault'],r['runs']['keel']
            q['vault']+=a['fast']
            q['keel']+=b['fast']
            if a['fast']!=b['fast']:q['gained' if a['fast'] else 'lost'].append(g['scene']['name'])
    braking={}
    for label in ('brake','old_brake'):
        rows=read(label)['rows']
        held=[r['hold'] for r in rows if r['hold']['held']]
        gaps=[g['runs']['vault']['brake']['margin'] for g in rows if g['runs']['vault']['brake']]
        braking[label]=dict(n=len(rows),held=len(held),moving=sum(bool(g['scene']['motions']) for g in rows),
                            gap2s=min(gaps,default=None),gap6s=min((h['minGap'] for h in held),default=None),
                            travel=max((abs(h['extraTravel']) for h in held),default=None))
    return dict(lock=read('lock'),rear=records,outcomes=outcomes,groups=groups,legacy=rec,braking=braking)


if __name__=='__main__':
    result=review()
    save('review',result)
    print('hind wheels',sum(v['resolved'] for v in result['rear']),'full routes',sum(v['route'] for v in result['rear']))
    print(result['legacy'],result['braking'])
