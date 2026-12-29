"""Fixed, shallow threshold policy on the identical post-Prism control bank."""
import numpy as np


def value(r):
    danger=r['state'] in ('collision','unstopped','fallen')
    cost=r['end']['joules']/530.+r['peak']*2.+r['recovery'] if r['fast'] else 0.
    return 20.*r['fast']-10.*danger+1.5*bool(r['brake'] and r['brake']['safe'])-cost


def thresholds(x,y,level=0):
    avg=y.mean(axis=0)
    best={'index':int(avg.argmax())}
    score=avg.max()*len(y)+3.
    if level>=3 or len(x)<32:return best
    split=None
    # Visible speed, attitude, commanded speed, optical measurements and
    # local feedback. No scenario identity, timing oracle or future feature.
    for j in (3,4,6,18,20,21,22,23,25,27,28,31,33):
        for cut in np.unique(np.quantile(x[:,j],[.2,.4,.6,.8])):
            mask=x[:,j]<=cut
            if min(sum(mask),sum(~mask))<14:continue
            trial=y[mask].sum(axis=0).max()+y[~mask].sum(axis=0).max()
            if trial>score:
                score=trial
                split=j,float(cut),mask
    if split:
        j,cut,m=split
        return dict(feature=j,cut=cut,width=float(x[:,j].std()*.42),
                    left=thresholds(x[m],y[m],level+1),right=thresholds(x[~m],y[~m],level+1))
    return best


def build(rows):
    result={}
    for name in ('air','land','approach'):
        usable=[r for r in rows if r.get('stage')==name]
        x=np.array([r['x'] for r in usable])
        y=np.array([[value(t) for t in r['runs']] for r in usable])
        result[name]=thresholds(x,y)
    return result


def rule(net,x,stage):
    z=net[stage]
    while 'feature' in z:
        z=z['left' if x[z['feature']]<=z['cut'] else 'right']
    return z['index'] if z['index']!=6 or (x[26]>=2 and x[19]<=.14) else 0
