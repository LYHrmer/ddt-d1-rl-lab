"""Second CEM pass. Restore freedom to shorten front preview under high yaw impulses."""
import argparse
from pathlib import Path
import numpy as np

from .traction_train import HARD, search
from .traction_policy import LOW

SEED=244116
# Focus the search around Quad's original front timing. Keep the trailing
# wheel's additional preview and use less thrust when a wheel unloads.
CENTER=np.array([.36,.30,.002,.017,.10,.026,.003,4.,.45,5.,1.,1.,-.32,-.00055,.024])


def schedule(i):
    return [HARD,('quad_rocks',(45112,44108,43112,45111,45115)[i],(.56,.60,.60,.52,.68)[i]),
            ('quad_cross',(45122,43106,43108,45124,45122)[i],(.54,.60,.60,.60,.54)[i]),
            ('quad_split',45131+i,.66 if i%2 else .56)]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    extra=[('quad_rocks',44108,.60),('quad_cross',45122,.54),('quad_cross',43108,.60)]
    search(args.out,args.jobs,center=CENTER,seed=SEED,initial=.56,floor=.11,low=LOW,batch=schedule,extra=extra)
