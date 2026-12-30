"""Causal audit of the rail-two return. Uses only training starts, never saved to the actor."""
import numpy as np
import torch
from .echo_train import Actor,pack,export
from .echo_world import frozen,windows,load,H,MEASURE
from .echo_data import save,read
from .echo_course import courses
from .nova_trial import run
from .echo_policy import Echo
from .step_env import SERVO_STEPS,SUBSTEPS

@torch.no_grad()
def calibration():
    wm=frozen()
    obs,cmd,goal,cost,ix=windows(load('validate')[0])
    a,b=obs[ix-1],obs[ix]
    report={}
    for k in range(H):
        t=ix+k
        a,(b,e)=b,wm(a,b,cmd[t-2],cmd[t-1],goal[t])
        if k in (1,3,7):
            measured=cost[t].square()*6.25
            pred=e.square()*6.25
            err=(b-obs[t+1])/torch.tensor(read('world')['scale'])
            report[20*(k+1)]=dict(n=len(t),rms=float(err.square().mean().sqrt()),
                energyMAE=float((measured-pred).abs().mean()),joules=float(measured.mean()),
                correlation=float(torch.corrcoef(torch.stack([measured,pred]))[0,1]))
    return report

def execute(scene,w):
    # Physical traces, including FIFO and all five servo pulses per packet.
    torques=[];packets=[];steps=[]
    def capture(s,a,init):
        if init:
            record=s.sensors.record
            def monitor(p,cmd):
                record(p,cmd)
                torques.append(p.d.ctrl.copy())
            s.sensors.record=monitor
        else:
            packets.append(a.last.copy())
            if a.start is not None and len(a.events)==1:steps.append(a.tick-1)
    r=run(scene,w,'echo',capture,True,Echo)
    seq=np.array(torques).reshape(len(packets),SERVO_STEPS,SUBSTEPS,16)[:,:,0,:]
    return np.array(packets),seq,steps,r

def check():
    weights=read('final')
    net=Actor()
    with torch.no_grad():
        for p,w in zip(net.parameters(),weights['echo'],strict=True):p.copy_(torch.tensor(w))
    rows=read('collect_identify')
    changed=[i for i,(a,b) in enumerate(zip(rows[::2],rows[1::2])) if a['rails'][0][0] and b['rails'][0][0]
             and a['rails'][1][0]!=b['rails'][1][0]]
    data,_=pack(['identify'])
    # Keep only the score attributed to rail 2 and only the 6 rail 1 motor channels.
    strata=torch.tensor([j for i in changed for j in [i*2,i*2+1]])
    z=data[strata]
    p,h=net(z[:,:,:44])
    effect=-(p[:,:,2:8]*z[:,:,80:81]*z[:,:,71:77]*z[:,:,52:58]).sum()/len(z)
    effect.backward()
    norm=float(torch.sqrt(sum(t.grad.square().sum() for t in net.parameters())))
    core=float(torch.sqrt(sum(t.grad.square().sum() for t in net.gru.parameters())))
    assert core>0. and norm>core
    # Opposite, equal-length probe steps around the deployed checkpoint.
    direction=[t.grad.detach()/norm for t in net.parameters()]
    def offset(step):
        with torch.no_grad():
            return dict(weights,echo=[(t+step*g).tolist() for t,g in zip(net.parameters(),direction)])
    plus,minus=offset(-.01),offset(.01)
    samples=[]
    for i,s in enumerate(courses('identify')):
        if i not in changed:continue
        a,u,t,r=execute(s,plus)
        b,v,q,h=execute(s,minus)
        common=np.array(sorted(k for k in set(t)&set(q) if k+1<min(len(u),len(v))),int)
        row=dict(name=s['name'],n=len(common),outcomes=[r['state'],h['state']])
        if len(common):
            d=abs(a[common]-b[common])
            diff=abs(u[common+1]-v[common+1])
            row.update(commandMax=d.max(0).tolist(),torqueMax=diff.max((0,1)).tolist(),
                firstTorque=diff[0].max(),different=int((diff.max((1,2))>1e-6).sum()))
        samples.append(row)
    out=dict(n=len(samples),pairs=samples,gradient=norm,core=core,probeStep=.01,world=calibration())
    save('path',out)
    print(len(samples),sum(bool(r.get('different')) for r in samples),core,out['world'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    check()
