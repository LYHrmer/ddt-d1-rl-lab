"""Secondary train-only, higher load excitation. Includes the unchanged parent."""
from concurrent.futures import ProcessPoolExecutor
from .apex_scan import rollout
from .apex_data import save
from .apex_course import practice
import time

def grid():
    return [[0,*x] for x in [(0,0,0,0),(0,-.52,0,0),(0,-.8,0,0),(.068,-.55,0,0),
          (-.058,-.55,0,0),(0,0,0,.32),(0,-.55,0,.32),(-.055,-.55,0,.32),
          (0,-.45,.12,.2),(-.045,-.44,-.09,.2)]]

if __name__=='__main__':
    start=time.monotonic()
    with ProcessPoolExecutor(8) as pool:
        scenes=list(practice('inspect'))
        batch=[]
        for row in pool.map(rollout,[(s,m) for s in scenes for m in grid()]):
            batch.append(row)
            if len(batch)%60==0:
                save('probe_train',batch)
                print(len(batch),round(time.monotonic()-start),flush=True)
