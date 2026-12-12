"""Compare two models on the same cases: paired bootstrap and paired permutation test.

    python -m sp.compare results/t/sp/predictions/test_predictions.csv \\
                         results/t/baseline/predictions/test_predictions.csv --names SP Baseline

Both files are prediction CSVs written by sp.train (or sp.predict with targets added).
The metric is ROC-AUC for classification files (prob_* columns; one-vs-rest macro for more
than two classes) and the C-index for survival files (risk column). Only cases present in
both files are used.

  bootstrap    1,000 patient-level replicates, resampling the same cases for both models:
               percentile 95% CIs of each model and of the difference A - B
  permutation  5,000 permutations that swap the two models' predictions within a random
               half of the cases; two-sided P for |A - B|, as (count + 1) / (5,000 + 1)
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from .metrics import cindex, roc_auc


def load(path):
    frame = pd.read_csv(path, dtype={'case_id': str}).set_index('case_id')
    if 'risk' in frame.columns:
        return frame[['time', 'event', 'risk']], 'cindex'
    prob = [c for c in frame.columns if c.startswith('prob_')]
    if not prob or 'true_label' not in frame.columns:
        raise SystemExit(f'{path}: needs true_label and prob_* columns, or time, event and risk')
    return frame[['true_label'] + prob], 'roc_auc'


def metric_fn(kind):
    if kind == 'cindex':
        def f(frame):
            if frame['event'].sum() < 2:
                return None
            return cindex(frame['time'].to_numpy(), frame['event'].to_numpy(), frame['risk'].to_numpy())
        return f

    def g(frame):
        prob = frame[[c for c in frame.columns if c.startswith('prob_')]].to_numpy()
        v = roc_auc(frame['true_label'].to_numpy(dtype=int), prob)
        return None if v != v else v
    return g


def prediction_columns(frame):
    return ['risk'] if 'risk' in frame.columns else [c for c in frame.columns if c.startswith('prob_')]


def paired_bootstrap(a, b, metric, n_boot=1000, seed=42):
    n = len(a)
    rng = np.random.default_rng(seed)
    va, vb = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        x, y = metric(a.iloc[idx]), metric(b.iloc[idx])
        if x is None or y is None:
            continue
        va.append(x)
        vb.append(y)
    return np.asarray(va), np.asarray(vb)


def paired_permutation_p(a, b, metric, n_perm=5000, seed=0):
    observed = abs(metric(a) - metric(b))
    cols = prediction_columns(a)
    rng = np.random.default_rng(seed)
    x1, x2 = a.copy(), b.copy()
    count = 0
    for _ in range(n_perm):
        swap = rng.random(len(a)) < 0.5
        for col in cols:
            x1[col] = np.where(swap, b[col].to_numpy(), a[col].to_numpy())
            x2[col] = np.where(swap, a[col].to_numpy(), b[col].to_numpy())
        p1, p2 = metric(x1), metric(x2)
        if p1 is not None and p2 is not None and abs(p1 - p2) >= observed:
            count += 1
    return (count + 1) / (n_perm + 1)


def compare(path_a, path_b, n_boot=1000, n_perm=5000, seed=42):
    a, kind = load(path_a)
    b, kind_b = load(path_b)
    if kind != kind_b:
        raise SystemExit('the two files are of different kinds (classification vs survival)')
    ids = sorted(set(a.index) & set(b.index))
    a, b = a.loc[ids], b.loc[ids]
    target = ['time', 'event'] if kind == 'cindex' else ['true_label']
    if not (a[target].to_numpy() == b[target].to_numpy()).all():
        raise SystemExit('the two files disagree on the targets of some cases')
    metric = metric_fn(kind)
    va, vb = paired_bootstrap(a, b, metric, n_boot, seed)
    d = va - vb
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {'metric': kind, 'n': len(ids),
            'a': {'value': float(metric(a)), 'ci95': ci(va)},
            'b': {'value': float(metric(b)), 'ci95': ci(vb)},
            'difference': {'value': float(metric(a) - metric(b)), 'ci95': ci(d)},
            'permutation_p': float(paired_permutation_p(a, b, metric, n_perm, seed=0)),
            'n_boot_valid': int(len(d))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--names', nargs=2, default=['A', 'B'])
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--n-perm', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--json', help='also write the result to this file')
    args = ap.parse_args(argv)
    r = compare(args.a, args.b, args.n_boot, args.n_perm, args.seed)
    label = 'ROC-AUC' if r['metric'] == 'roc_auc' else 'C-index'
    na, nb = args.names
    print(f'{label} on {r["n"]} shared cases')
    for key, name in (('a', na), ('b', nb)):
        print(f'  {name:<10s} {r[key]["value"]:.3f}  (95% CI {r[key]["ci95"][0]:.3f}-{r[key]["ci95"][1]:.3f})')
    d = r['difference']
    print(f'  {na} - {nb}: {d["value"]:+.3f}  (95% CI {d["ci95"][0]:+.3f} to {d["ci95"][1]:+.3f}); '
          f'paired permutation P = {r["permutation_p"]:.3g}')
    if args.json:
        r['names'] = args.names
        with open(args.json, 'w') as f:
            json.dump(r, f, indent=2)
    return 0


if __name__ == '__main__':
    sys.exit(main())
