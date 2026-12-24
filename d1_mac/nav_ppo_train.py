"""Train the local velocity residual with clipped PPO on a depth-only 2-D plant."""
import argparse
import ctypes as c
import json
from pathlib import Path
import subprocess
import time

import torch
from torch import nn

HERE = Path(__file__).parent


def simulator(output, task):
    source = 'nav_people_env.cpp' if task=='density' else f'nav_{task}_env.cpp'
    flags = ['-DD1_DENSITY'] if task=='density' else []
    lib = output/'plant.so'
    subprocess.run(['c++',*flags,'-std=c++17','-O3','-fPIC','-shared',str(HERE/source),
                    '-o',str(lib)],check=True)
    sim = c.CDLL(str(lib.resolve()))
    sim.nav_reset.argtypes = [c.c_int,c.c_int,c.c_double,c.c_void_p]
    sim.nav_step.argtypes = [c.c_double,c.c_void_p,c.c_void_p,c.c_void_p]
    sim.nav_reset.restype = sim.nav_step.restype = None
    return sim


def network(outputs, gain, inputs):
    model = nn.Sequential(nn.Linear(inputs,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,outputs))
    for layer in model[::2]:
        nn.init.orthogonal_(layer.weight,gain if layer is model[-1] else 1.41)
        nn.init.zeros_(layer.bias)
    return model


def export(actor, path, iteration, task):
    name = {'ppo':'navPPOWeights','motion':'navMotionWeights','people':'navPeopleWeights','density':'navDensityWeights'}[task]
    layers = [dict(w=l.weight.detach().numpy().astype(float).round(8).tolist(),
                   b=l.bias.detach().numpy().astype(float).round(8).tolist()) for l in actor[::2]]
    data = dict(version=1,iteration=iteration,layers=layers)
    path.write_text('export const '+name+'='+json.dumps(data,separators=(',',':'))+';\n')


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    sim = simulator(out,args.task)
    inputs = {'ppo':31,'motion':84,'people':85,'density':91}[args.task]
    n,h = args.parallel,64
    actor,critic = network(3,.05,inputs),network(1,1.,inputs)
    opt = torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=.002,eps=1e-5)
    state = torch.empty(n,inputs)
    sim.nav_reset(n,args.seed,.1,state.data_ptr())
    obs,actions,stats = torch.empty(h,n,inputs),torch.empty(h,n,3),torch.empty(h,n,6)
    oldlog,values,advantages = (torch.empty(h,n) for _ in range(3))
    report = dict(inputs=inputs,seed=args.seed,parallel=n,horizon=h,iterations=args.iterations,history=[])
    if args.task in ('people','density'):
        report['task']=args.task
    if args.task=='density':
        report['schedule_iterations']=args.iterations
    start = time.monotonic()
    for iteration in range(1,(args.stop_after or args.iterations)+1):
        fraction = (iteration-1)/args.iterations
        hard = min(1.,.1+fraction*2.6)
        sigma = .46-.29*fraction
        opt.param_groups[0]['lr'] = .0022*(1-.88*fraction)
        with torch.no_grad():
            for t in range(h):
                obs[t].copy_(state)
                values[t] = critic(state).flatten()
                noise = torch.randn(n,3)
                actions[t] = actor(state)+sigma*noise
                oldlog[t] = -.5*noise.square().sum(1)
                sim.nav_step(hard,actions[t].data_ptr(),state.data_ptr(),stats[t].data_ptr())
            val,gae = critic(state).flatten(),0
            for t in reversed(range(h)):
                discount = .99*(1-stats[t,:,1])
                delta = stats[t,:,0]+discount*val-values[t]
                advantages[t] = gae = delta+discount*.95*gae
                val = values[t]
            returns = (values+advantages).flatten()
            # Actions with zero mixing cannot influence reward or dynamics.
            idx = torch.where(stats[:,:,4].flatten()>.001)[0]
            adv = advantages.flatten()
            adv = (adv-adv[idx].mean())/(adv[idx].std()+1e-6)
        x,u,lp = obs.flatten(0,1),actions.flatten(0,1),oldlog.flatten()
        for epoch in range(4):
            batches = idx[torch.randperm(len(idx))].chunk(8)
            for i,j in zip(batches,torch.randperm(h*n).chunk(8)):
                logp = -.5*((u[i]-actor(x[i]))/sigma).square().sum(1)
                ratio = (logp-lp[i]).exp()
                surrogate = torch.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i])
                value_loss = (critic(x[j]).flatten()-returns[j]).square().mean()
                loss = -surrogate.mean()+.15*value_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                for model in (actor,critic):
                    nn.utils.clip_grad_norm_(model.parameters(),.65)
                opt.step()
        if iteration==1 or iteration%10==0 or iteration==(args.stop_after or args.iterations):
            done = stats[stats[:,:,1]>0]
            row = dict(iteration=iteration,steps=iteration*h*n,hard=round(hard,3),sigma=round(sigma,4),
                       episodes=len(done),success=round(done[:,2].mean().item(),4),
                       meanGap=round(done[:,3].mean().item(),3),
                       meanSeconds=round(done[:,5].mean().item(),3),elapsed=round(time.monotonic()-start,2))
            print(row,flush=True)
            report['history'].append(row)
            (out/'training.json').write_text(json.dumps(report,indent=2)+'\n')
            export(actor,out/f'policy-{iteration}.js',iteration,args.task)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument('--motion',dest='task',action='store_const',const='motion',help='moving carts')
    tasks.add_argument('--people',dest='task',action='store_const',const='people',help='pedestrian flows and occlusions')
    tasks.add_argument('--density',dest='task',action='store_const',const='density',help='dense pedestrian flows with signed speed control')
    parser.set_defaults(task='ppo')
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,default=33071)
    parser.add_argument('--iterations',type=int,default=180)
    parser.add_argument('--parallel',type=int,default=256)
    parser.add_argument('--stop-after',type=int,help='Stop at an earlier checkpoint without changing the PPO schedule')
    args = parser.parse_args()
    if args.stop_after is not None and not 1<=args.stop_after<=args.iterations:
        parser.error('--stop-after must lie within the training schedule')
    train(args)
