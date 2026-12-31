from pathlib import Path
import json
ROOT=Path(__file__).parent/'results/forge'


def read(key):
    return json.loads((ROOT/(key+'.json')).read_bytes())


def save(key,data):
    (ROOT/(key+'.json')).write_text(json.dumps(data,separators=(',',':'),allow_nan=False,default=lambda v:v.item())+'\n')
