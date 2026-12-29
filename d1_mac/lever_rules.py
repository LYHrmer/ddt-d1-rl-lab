"""A matched shallow threshold controller, plus a constant residual comparator."""
import numpy as np


def pick(net,x,stage,mode):
    if stage=='load' and mode=='constant':return net['constant']
    node=net[stage]
    while 'feature' in node:
        node=node['left' if x[node['feature']]<=node['cut'] else 'right']
    return node['index']


def utility(t,stage):
    danger=t['state'] in ('collision','fallen','unstopped')
    stopped=t['brake'] and t['brake']['safe']
    outcome=24.*t['fast']-14.*danger+2.*bool(stopped)-3.*(t['state']=='fallen')
    if stage=='brake':return outcome+3.*float(bool(stopped and t['reason']=='forecast'))
    gap=min(t['gaps'][0])
    return outcome+(16*min(.06,gap)-2*t['peak']-5*t['recovery']-t['energy']/155.)*t['fast']


def tree(x,y,features,depth=0):
    mean=y.mean(axis=0)
    leaf=dict(index=int(mean.argmax()))
    score=len(x)*mean.max()+5.
    if depth>=3 or len(x)<36:return leaf
    best=None
    for j in features:
        for cut in np.unique(np.quantile(x[:,j],[.12,.24,.36,.48,.6,.72,.84])):
            mask=x[:,j]<=cut
            if min(sum(mask),sum(~mask))<15:continue
            value=y[mask].sum(axis=0).max()+y[~mask].sum(axis=0).max()
            if value>score:best=(j,float(cut),mask);score=value
    if best is None:return leaf
    j,cut,m=best
    if x.shape[1]==20:cut=float((x[m,j].max()+x[~m,j].min())/2)
    return dict(feature=j,cut=cut,width=float(x[:,j].std()*.39),
                left=tree(x[m],y[m],features,depth+1),right=tree(x[~m],y[~m],features,depth+1))


def fit():
    from .lever_data import read,save,ROOT
    assert not (ROOT/'lock.json').exists()
    result={}
    for k,stage in [('train','load'),('halt','brake')]:
        rows=[r for r in read(k) if 'runs' in r]
        x=np.array([r['x'] for r in rows])
        y=np.array([[utility(a,stage) for a in r['runs']] for r in rows])
        result[stage]=tree(x,y,[15] if stage=='brake' else range(x.shape[1]))
        if stage=='load':result['constant']=int(y.mean(axis=0).argmax())
        print(k,'mean',y.mean(axis=0),'splits',str(result[stage]).count('feature'))
    save('tree',result)


if __name__=='__main__':fit()
