"""Audit the Fashion-MNIST curves and report paired effects without retraining."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]


def average(values):
    return float(np.mean(values)) if values else None


def analyze(folder):
    config = json.loads((folder / 'manifest.json').read_text())['config']
    methods = [spec['name'] for spec in config['methods']]
    rates, seeds = config['learning_rates'], config['seeds']
    with (folder / 'summary.csv').open(newline='') as file:
        raw = list(csv.DictReader(file))
    indexed = {}
    for row in raw:
        method, lr, seed = row['method'], float(row['lr']), int(row['seed'])
        key = (method, lr, seed)
        assert key not in indexed
        directory = folder / f'{method}_lr{lr}_s{seed}'
        for name, field in [('metrics.csv','metrics_sha256'), ('checkpoint.pt','checkpoint_sha256')]:
            assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == row[field]
        with (directory / 'metrics.csv').open(newline='') as file:
            data = list(csv.DictReader(file))
        losses = np.array([float(r['loss']) for r in data])
        steps = np.array([int(r['step']) for r in data])
        acc = float(data[-1]['accuracy'])
        assert list(steps) == list(range(0, int(row['step'])+1, config['eval_every']))
        hit = next((int(steps[k]) for k in range(len(steps) - config['target_patience'] + 1)
                    if np.all(losses[k:k+config['target_patience']] <= config['target_ce'])), None)
        assert (None if row['target_step']=='' else int(row['target_step'])) == hit
        spikes = int(np.sum(losses[1:] > 1.2 * losses[:-1]))
        assert spikes == int(row['spikes'])
        if row['status'] == 'complete':
            assert steps[-1] == config['steps'] and np.isfinite(losses).all()
            assert float(row['ce']) == losses[-1] and float(row['accuracy']) == acc
        indexed[key] = dict(ce=losses[-1], accuracy=acc, target=hit, spikes=spikes,
                            complete=row['status']=='complete', pair=(row['initial_sha256'],row['batches_sha256']))
    assert set(indexed) == set(itertools.product(methods,rates,seeds))
    for seed in seeds:
        assert len({indexed[(m,lr,seed)]['pair'] for m in methods for lr in rates}) == 1
    groups, effects = [], []
    for lr in rates:
        for m in methods:
            runs = [indexed[(m,lr,s)] for s in seeds]
            finished = [r for r in runs if r['complete']]
            hits = [r['target'] for r in runs if r['target'] is not None]
            groups.append(dict(method=m, lr=lr, n=len(runs), complete=len(finished),
                               ce=average([r['ce'] for r in finished]),
                               accuracy=average([r['accuracy'] for r in finished]),
                               reached=len(hits), target=average(hits),
                               spikes=[r['spikes'] for r in runs]))
        for m, ref in [('mix9999','mix999'), ('mix999','adamw'), ('mix9999','adamw')]:
            valid = [s for s in seeds if indexed[(m,lr,s)]['complete'] and indexed[(ref,lr,s)]['complete']]
            diff = [float(indexed[(m,lr,s)]['ce']-indexed[(ref,lr,s)]['ce']) for s in valid]
            mean = average(diff)
            margin = float(t.ppf(.975,len(diff)-1)*np.std(diff,ddof=1)/np.sqrt(len(diff))) if len(diff)>1 else None
            effects.append(dict(lr=lr, method=m, reference=ref, seeds=valid, differences=diff,
                                mean=mean, lower_loss=sum(d<0 for d in diff),
                                ci95=[mean-margin,mean+margin] if margin is not None else None))
    report = dict(comparisons='Same seeds, initial model and batches. CIs are paired-t, conditional on these data and settings.',
                  groups=groups, paired_ce=effects)
    temp = folder / 'analysis.tmp'
    temp.write_text(json.dumps(report,indent=2,allow_nan=False))
    temp.replace(folder / 'analysis.json')
    if all(r['complete'] for r in indexed.values()):
        (folder / 'COMPLETE').write_text(f'{len(indexed)} verified runs\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results/fashion_adamw_ademamix_01')
    analyze(parser.parse_args().results)
