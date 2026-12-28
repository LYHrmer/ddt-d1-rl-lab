"""Export a self-contained inspector for matched outcomes. No fitting or rollouts."""
import argparse
import json
from pathlib import Path

from .grip_split_value import HEADS, ROOT, balanced_model, balanced_signatures, predict
from .split_value_targets import GAP, effects, read, scores


def examples(work):
    policy = balanced_model()
    records = []
    for group in ('confirmation', 'archive', 'extra', 'near', 'counter'):
        for trial in read(work, group):
            c = trial['case']
            for row in trial['rows']:
                delta, interaction = effects(row)
                terminal = len({a['failed'] for a in row['arms']}) == 2
                # Show every strong confirmation point and all training points
                # where the four branches disagree about a terminal event.
                test = group == 'confirmation'
                if not terminal and not (test and max(abs(delta)) >= GAP):
                    continue
                name = ('CV' if c['group'] == 'moving' else 'CL') + str(c['index']) if test else c['name']
                values = [predict(policy['heads'][k], row['obs']) for k in HEADS]
                records.append(dict(
                    source=group, name=name, tick=row['tick'], start=c['start'], end=c['end'],
                    terminal=terminal, values=values, delta=delta.tolist(), interaction=interaction.tolist(),
                    arms=[dict(a, scores=scores(a).tolist()) for a in row['arms']]))
    records.sort(key=lambda r: (r['source'] != 'confirmation', not r['terminal'], -abs(r['delta'][1])))
    return dict(weights=balanced_signatures(), threshold=[policy['threshold'][k] for k in HEADS],
                gap=GAP, rows=records)


def export(data, output):
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace('/* DATA */null', payload), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--work', type=Path, help='Rebuild examples from raw samples')
    args = parser.parse_args()
    path = ROOT / 'examples.json'
    if args.work:
        from .select_phase import save
        save(path, examples(args.work))
    data = json.loads(path.read_text())
    if data['weights'] != balanced_signatures():
        raise ValueError('Example weights do not match')
    export(data, args.output)
