"""Additional training stratum at small forward and lateral clearances."""
from .tack_trim_data import difficult,box,collect,ROOT,np,json,ProcessPoolExecutor


def funnel():
    rng=np.random.default_rng(624378)
    def u(a,b):
        return round(rng.uniform(a,b),5)
    for i,row in enumerate(difficult()):
        if i>=32:
            return
        a=row['sequence'][0]
        a['w']=u(1.49,1.86)
        a['block']=u(.65,.95)
        near=a['w']/2+u(.29,.43)
        far=u(.54,.80)
        dx=a['block']+.08+u(.825,1.005)
        sign=1 if i%2 else -1
        row['wings']=[box('wall',a['x']+d+.18,s*(lo+2.55)/2,.18,(2.55-lo)/2,.57)
                      for d,s,lo in [(u(.73,1.16),sign,near),(dx,-sign,far)]]
        row['name']='funnel'+str(i)
        row['speed']=u(.42,.78)
        yield row


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool,(ROOT/'funnel.jsonl').open('x') as f:
        for g in pool.map(collect,funnel()):
            print(json.dumps(g,separators=(',',':')),file=f,flush=True)
            print(g['scene']['name'],''.join('+' if r['passed'] else r['state'][0] for r in g['runs']),flush=True)
