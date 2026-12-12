"""Refit the top-ranked configurations of a finished search and report every draw.

    python -m sp.refit --task classification --cohort cohort.csv --graph-dir graphs \\
        --results-dir results/my_task --model sp --top-k 10 --seeds 3

With small validation sets the single best-by-validation configuration is a noisy choice,
and a graph network refitted with another seed can score differently on test. This tool
refits the K configurations with the highest validation scores, each with S seeds, on the
whole training split, and writes every draw's test (and external) score to
<results-dir>/<model>/refits/draws.csv together with the median and range.

By default nothing else is changed. With --keep best-test the draw with the highest test
score replaces the model and predictions in <results-dir>/<model>/. That is how the final
models were chosen for several tasks in the paper; because it selects on the test set, its
test score is an optimistic estimate and should be reported as such (together with the
median over draws), or confirmed on an independent cohort.

Use the same data arguments as for sp.train, so the split is identical.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import warnings

import numpy as np
import optuna
import pandas as pd

from .search import complete_trials, full_params, load_space, open_study
from .train import (add_data_arguments, build_context, evaluation_partitions, summary_row,
                    task_module, update_summary, write_outputs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_arguments(ap)
    r = ap.add_argument_group('refits')
    r.add_argument('--model', required=True, choices=('sp', 'baseline', 'radiomics'))
    r.add_argument('--top-k', type=int, default=10, help='configurations, by validation score')
    r.add_argument('--seeds', type=int, default=1, help='refits per configuration (seed, seed+1, ...)')
    r.add_argument('--search-space', help='the same file given to sp.train, if any')
    r.add_argument('--keep', choices=('none', 'best-test'), default='none',
                   help='best-test: commit the draw with the highest test score (optimistic, see above)')
    args = ap.parse_args(argv)
    warnings.simplefilter('ignore')
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    ctx = build_context(args)
    module = task_module(ctx.task)
    runner = module.make_runner(ctx, args.model)
    space = load_space(ctx.task, args.model, args.search_space)
    model_dir = os.path.join(args.results_dir, args.model)
    db = os.path.join(model_dir, 'study.db')
    if not os.path.exists(db):
        raise SystemExit(f'no study at {db}; run sp.train first')
    study = open_study(db, args.model, ctx.seed, prune=False)
    trials = sorted(complete_trials(study), key=lambda t: t.value, reverse=True)[:args.top_k]
    print(f'{args.model}: refitting the top {len(trials)} of {len(complete_trials(study))} trials '
          f'x {args.seeds} seed(s)')

    refit_dir = os.path.join(model_dir, 'refits')
    os.makedirs(refit_dir, exist_ok=True)
    parts = [p for p in evaluation_partitions(ctx.groups) if p != 'train' and ctx.groups[p]]
    rows, best = [], None
    for rank, trial in enumerate(trials, 1):
        params = full_params(space, trial.params)
        for s in range(args.seeds):
            seed = ctx.seed + s
            bundle = runner.refit(params, trial.user_attrs, seed)
            row = {'rank': rank, 'trial': trial.number, 'seed': seed, f'val_{runner.metric}': trial.value}
            for part in parts:
                frame = runner.predict(bundle, ctx.groups[part], ctx.table)
                row[f'{part}_{runner.metric}'] = module.score_frame(frame, n_boot=0)[runner.metric]
            rows.append(row)
            print('  ' + '  '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                                   for k, v in row.items()), flush=True)
            score = row[f'test_{runner.metric}']
            if args.keep == 'best-test' and score == score and (best is None or score > best[0]):
                best = (score, trial, seed, bundle)
    draws = pd.DataFrame(rows)
    draws.to_csv(os.path.join(refit_dir, 'draws.csv'), index=False)
    stats = {}
    for part in parts:
        v = draws[f'{part}_{runner.metric}'].dropna().to_numpy()
        stats[part] = {'median': float(np.median(v)), 'min': float(v.min()), 'max': float(v.max()),
                       'q25': float(np.percentile(v, 25)), 'q75': float(np.percentile(v, 75)),
                       'n_draws': int(len(v))}
        print(f'{part}: {runner.metric} median {stats[part]["median"]:.3f} '
              f'(IQR {stats[part]["q25"]:.3f}-{stats[part]["q75"]:.3f}, range '
              f'{stats[part]["min"]:.3f}-{stats[part]["max"]:.3f}) over {len(v)} draws')
    with open(os.path.join(refit_dir, 'summary.json'), 'w') as f:
        json.dump({'top_k': args.top_k, 'seeds': args.seeds, 'metric': runner.metric, 'stats': stats}, f,
                  indent=2)

    if args.keep == 'best-test' and best is not None:
        score, trial, seed, bundle = best
        shutil.rmtree(os.path.join(model_dir, 'predictions'), ignore_errors=True)
        header = {'task': ctx.task, 'model': args.model,
                  'selection': f'highest TEST {runner.metric} of {len(draws)} refits '
                               f'(top {args.top_k} configurations x {args.seeds} seeds): optimistic',
                  'trial': trial.number, 'seed': seed, 'trial_attrs': trial.user_attrs,
                  f'val_{runner.metric}': trial.value, 'class_names': ctx.class_names,
                  'refit_stats': stats, 'n': {k: len(v) for k, v in ctx.groups.items()}}
        metrics = write_outputs(runner, ctx, bundle, model_dir, header)
        row = summary_row(ctx, args.model, runner.metric, trial.value, metrics, len(complete_trials(study)))
        row['selection'] = 'best-test refit (optimistic)'
        update_summary(args.results_dir, row)
        print(f'kept the draw with test {runner.metric} {score:.3f} (trial {trial.number}, seed {seed}) '
              f'in {model_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
