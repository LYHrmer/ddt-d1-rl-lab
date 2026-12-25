"""Continuous phase, axle transfer and wheel speed action during deceleration."""
from pathlib import Path
import numpy as np
from .grip_online import clip

ROOT = Path(__file__).parent / 'results/stair_joint'
LIMIT = np.array([.085,.085,.065,.065, .16,.25,4.,.16,.25,4., .15,.15,3.,3.,3.,3.])
VERSION = 'd1-coupled-phase-v1'


def coordinate(agent, out, base, body, speed, edges, force, w, ablate=None):
    # Use the existing low-pass command derivative. A gradual blend avoids a
    # discrete speed switch. The policy has no access to the command schedule.
    gain = clip(12*agent.braking)
    if gain < .01:
        return out
    tall = [x for x,h in edges if .073<h<=.125 and -.39<x<.58]
    if not tall:
        return out
    front,rear = sum(force[:2]),sum(force[2:])
    fp,rp = agent.support
    current = (front-rear)/(front+rear+60.)
    lead = (fp-rp)/(fp+rp+agent.uncertainty+100.)
    balance = .5*(current+lead)
    error = max(-1.,min(1.,(body[0]-speed)*4.))
    urgency = .45*agent.braking+.55*error
    # A shared phase drives the leg trajectory and propulsion from the other axle.
    df,dr = w[0]+balance*w[2], w[1]-balance*w[3]
    if ablate == 'phase':
        df=dr=0.
    f = max(0.,max(1.-abs(x-.285-df)/.133 for x in tall))
    r = max(0.,max(1.-abs(x+.027-dr)/.131 for x in tall))
    a = max(0.,max(min(1.,(.50-x)/.14,(x+.35)/.15) for x in tall))
    if ablate == 'load':
        balance=0.
    y = np.array([f*w[4], f*(w[5]+w[10]*balance),
                  r*w[6]+a*(w[12]*urgency+w[14]*balance),
                  r*w[7], r*(w[8]-w[11]*balance),
                  f*w[9]+a*(w[13]*urgency-w[15]*balance)])
    if ablate == 'drive':
        y[2]=y[5]=0.
    agent.coord_gain = gain*a
    agent.coord_phase = (df,dr)
    agent.coord_count += 1
    return np.clip(out + gain*(base-out+.9*y), [-.25,-.40,-5.]*2,[.25,.40,5.]*2)
