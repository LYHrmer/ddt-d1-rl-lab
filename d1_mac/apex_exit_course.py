"""Fresh independent streams for the supplemental handoff test only."""
from . import apex_course as original
from types import FunctionType

SEEDS={k:v+41983022027 for k,v in original.SEEDS.items()}
COUNTS=dict(original.COUNTS,train=112,dev=64,stop_dev=24)

def samples(split):
    # Bind the unchanged course generator to private constants. Do not patch
    # the sealed module or re-use its evaluated courses.
    new=FunctionType(original.courses.__code__,dict(vars(original),SEEDS=SEEDS,COUNTS=COUNTS))
    if split not in ('train','dev','stop_dev','test','stress','pair_stop','brake'):raise ValueError(split)
    for i,row in enumerate(new(split)):
        row['name']='handoff_'+split+str(i)
        if split in ('dev','train') and i%3:
            row['speed']=2.235+(i*43%76)*.001
        yield row
