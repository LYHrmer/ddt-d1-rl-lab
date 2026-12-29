from pathlib import Path
import json
ROOT=Path(__file__).parent/'results/cedar'


def read(key):
    return json.loads((ROOT/(key+'.json')).read_bytes())


def save(key,data):
    (ROOT/(key+'.json')).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
