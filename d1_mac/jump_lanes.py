"""Geometry for the closed camera trial. No planner or actor imports this module."""
from random import Random


def lanes():
    # x centre, height, longitudinal depth, lateral span, landing obstruction
    presets = {
        'leap': (2.5,.11,.04,1.64,False),
        'leapPrevious': (2.5,.11,.04,1.64,False),
        'leapPower': (2.5,.11,.04,1.64,False),
        'leapRecovery': (2.5,.11,.04,1.64,False),
        'leapLow': (2.5,.015,.04,1.64,False),
        'leapStep': (2.5,.05,.04,1.64,False),
        'leapLong': (2.5,.11,.32,1.64,False),
        'leapTall': (2.5,.18,.04,1.64,False),
        'leapBlock': (2.5,.11,.04,1.64,True),
    }
    rng=Random(131731)
    for i in range(72):
        h,d,blocked = [
            (rng.uniform(.015,.023),.04,False),
            (rng.uniform(.036,.058),.04,False),
            (rng.uniform(.085,.115),.04,False),
            (rng.uniform(.094,.113),rng.uniform(.032,.05),False),
            (rng.uniform(.157,.205),.04,False),
            (.11,rng.uniform(.20,.38),False),
            (rng.choice((.05,.11)),.04,True),
            (rng.uniform(.027,.09),.04,False),
        ][i%8]
        presets[f'leapTrain{i}']=(rng.uniform(2.32,2.68),h,d,rng.uniform(.95,1.9),blocked)
    # Independent geometry and cruise set. Keep each natural origin disjoint.
    rng=Random(131803)
    for i in range(24):
        presets[f'leapEval{i}']=(rng.uniform(2.32,2.68),.11,.04,rng.uniform(.95,1.9),False)
    for i in range(20):
        h,d,b=[(.015,.04,False),(.05,.04,False),(.18,.04,False),
               (.11,.30,False),(.11,.04,True)][i%5]
        presets[f'leapMix{i}']=(rng.uniform(2.32,2.68),h,d,rng.uniform(.95,1.9),b)
    for name,values in presets.items():
        x,h,d,w,b=[round(t,5) for t in values]
        pieces=[dict(kind='hurdle',x=x,y=0.,z=h/2,hx=d/2,hy=w/2,hz=h/2)]
        if b:
            pieces.append(dict(kind='hurdle',x=x+.70,y=0.,z=.17,hx=.08,hy=.75,hz=.17))
        yield name,pieces
