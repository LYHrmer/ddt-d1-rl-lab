"""Route-level validation of the clearance heads within the value training set."""
import numpy as np
from .vault_value import read,save,fit
from .vault_gap import unpack,predict


def validate(rows):
    assert len(rows)==192
    ids=np.random.default_rng(89067).permutation(len(rows))%6
    scores=[[],[]]
    for fold in range(6):
        train=[r for r,g in zip(rows,ids) if g!=fold]
        net=fit(train)
        model=unpack(net)
        for r,g in zip(rows,ids):
            if g!=fold:continue
            for i,age,x in r['samples']:
                pred=predict(model,x)
                for k,y in enumerate(r['targets'][i]):
                    if y is not None:scores[k].append((age,y,pred[k],net['mean'][k]))
    result={}
    for name,records in zip(('front','rear'),scores):
        for age in (0,8):
            y,x,b=np.array([row[1:] for row in records if row[0]==age]).T
            result[name+str(age)]=dict(n=len(y),mae=float(np.mean(abs(x-y))),
                constantMAE=float(np.mean(abs(b-y))),low=int(sum(y<.02)),
                flagged=int(sum(x<.02)),correct=int(sum((x<.02)&(y<.02))))
    return dict(folds=ids.tolist(),scores=result)


if __name__=='__main__':
    metrics=validate(read('returns'))
    print(metrics['scores'])
    save('crossfit',metrics)
