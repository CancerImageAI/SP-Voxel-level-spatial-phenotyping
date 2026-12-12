"""Hyperparameter search and refit of SP, Baseline and Radiomics for one task.

    python -m sp.train --task classification --cohort cohort.csv --graph-dir graphs \\
        --radiomics-file radiomics.csv --results-dir results/my_task --n-trials 200

For every model the protocol is the same:
  1. Optuna (TPE sampler) searches the hyperparameters. Each trial trains on the 'fit'
     split and is scored on the 'val' split (ROC-AUC, or C-index for survival). The
     study is stored in SQLite, so an interrupted search resumes where it stopped.
  2. The best configuration is refitted on the whole training split (fit + val) and
     predicts the test split and every external cohort. Test cases are never used in 1-2.

All models use the same cases: the cohort table, intersected with the cases that have a
graph and, when --radiomics-file is given, a radiomics row.

Outputs, under --results-dir:
    split.csv                         partition of every case used
    summary.csv                       one row per model: validation and test scores
    <model>/study.db                  Optuna study
    <model>/best_params.json          configuration, validation score, test metrics
    <model>/model.pt | model.joblib   the refitted model
    <model>/predictions/<partition>_predictions.csv
with <model> in sp, baseline, radiomics.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from types import SimpleNamespace

import optuna
import pandas as pd
import torch

from . import classification, survival
from .cohort import (SEED, TEST_SIZE, VAL_SIZE, check_classes, check_events, describe, load_cohort,
                     make_split, restrict, split_table)
from .data import available_graphs, configure_device, graph_in_dim, pooled_features
from .search import complete_trials, full_params, load_space, open_study, suggest
from .tabular import read_feature_table

MODELS = ('sp', 'baseline', 'radiomics')
TASK_DEFAULTS = {'classification': dict(max_epochs=60, patience=8),
                 'survival': dict(max_epochs=120, patience=15)}


def add_data_arguments(ap):
    g = ap.add_argument_group('data')
    g.add_argument('--task', required=True, choices=('classification', 'survival'))
    g.add_argument('--cohort', required=True, help='cohort CSV (see sp/cohort.py for the columns)')
    g.add_argument('--graph-dir', help='folder of <case_id>.pt graphs (needed by sp and baseline)')
    g.add_argument('--radiomics-file', help='PyRadiomics CSV with a case_id column (needed by radiomics)')
    g.add_argument('--results-dir', required=True)
    g.add_argument('--label-column', default='label')
    g.add_argument('--time-column', default='time')
    g.add_argument('--event-column', default='event')
    g.add_argument('--patient-column', default='patient_id')
    g.add_argument('--split-column', default='split')
    g.add_argument('--class-names', nargs='+', help='class names in label order (default: from the labels)')
    g.add_argument('--test-size', type=float, default=TEST_SIZE)
    g.add_argument('--val-size', type=float, default=VAL_SIZE)
    g.add_argument('--seed', type=int, default=SEED, help='seed of the split, models and sampler')
    t = ap.add_argument_group('training')
    t.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    t.add_argument('--cpu-threads', type=int, default=None)
    t.add_argument('--gpu-memory-fraction', type=float, default=None,
                   help='cap on this process\'s share of GPU memory (for shared GPUs)')
    t.add_argument('--max-nodes', type=int, default=15000,
                   help='larger tumour graphs are subsampled to this many voxels (fixed per case)')
    t.add_argument('--max-epochs', type=int, default=None, help='SP (default 60; survival 120)')
    t.add_argument('--patience', type=int, default=None, help='SP early stopping (default 8; survival 15)')
    t.add_argument('--min-epochs', type=int, default=1,
                   help='SP: no checkpoint or early stop before this epoch (helps small validation sets)')
    t.add_argument('--max-epochs-linear', type=int, default=400, help='survival Baseline')
    t.add_argument('--patience-linear', type=int, default=30, help='survival Baseline')
    t.add_argument('--balanced-sampler', action='store_true',
                   help='SP classification: class-balanced training batches')
    t.add_argument('--cache-graphs', action='store_true',
                   help='keep subsampled graphs in memory (faster; about max_nodes x 3 kB per case)')
    t.add_argument('--n-boot', type=int, default=1000, help='bootstrap replicates for the 95%% CIs')
    return ap


def build_context(args):
    """Cohort, split, inputs and options shared by every model of one task."""
    table, class_names = load_cohort(args.cohort, args.task, args.label_column, args.time_column,
                                     args.event_column, args.patient_column, args.split_column,
                                     args.class_names)
    groups = make_split(table, args.task, args.test_size, args.val_size, args.seed)
    available = set(table.index)
    features = None
    if args.graph_dir:
        graphs = available_graphs(args.graph_dir)
        if not graphs:
            raise SystemExit(f'no .pt graphs in {args.graph_dir}')
        available &= graphs
    if args.radiomics_file:
        features = read_feature_table(args.radiomics_file)
        available &= set(features.index)
    dropped = len(table) - len(available)
    if dropped:
        print(f'{dropped} of {len(table)} cohort cases lack a graph or radiomics row and are left out')
    groups = restrict(groups, available)
    if args.task == 'classification':
        check_classes(table, groups, len(class_names))
    else:
        check_events(table, groups)
    defaults = TASK_DEFAULTS[args.task]
    ctx = SimpleNamespace(
        task=args.task, table=table, groups=groups, class_names=class_names,
        graph_dir=args.graph_dir, features=features, seed=args.seed,
        device=configure_device(args.device, args.cpu_threads, args.gpu_memory_fraction),
        max_nodes=args.max_nodes, max_epochs=args.max_epochs or defaults['max_epochs'],
        patience=args.patience or defaults['patience'], min_epochs=args.min_epochs,
        max_epochs_linear=args.max_epochs_linear, patience_linear=args.patience_linear,
        balanced_sampler=args.balanced_sampler, cache_graphs=args.cache_graphs,
        n_boot=args.n_boot, in_dim=None, _pooled=None)
    if args.graph_dir:
        ctx.in_dim = graph_in_dim(args.graph_dir, groups['fit'][0])

    def pooled_frame():
        if ctx._pooled is None:
            ids = sorted({c for name, v in groups.items() if name != 'train' for c in v})
            matrix, kept = pooled_features(args.graph_dir, ids)
            ctx._pooled = pd.DataFrame(matrix, index=kept,
                                       columns=[f'tap_{k}' for k in range(matrix.shape[1])])
        return ctx._pooled
    ctx.pooled_frame = pooled_frame
    return ctx


def task_module(task):
    return classification if task == 'classification' else survival


def evaluation_partitions(groups):
    return ['train', 'test'] + [n for n in groups if n not in ('fit', 'val', 'train', 'test')]


def write_outputs(runner, ctx, bundle, out_dir, header):
    """Predict train / test / external cohorts, save model, predictions and metrics."""
    module = task_module(ctx.task)
    pred_dir = os.path.join(out_dir, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)
    metrics = {}
    for part in evaluation_partitions(ctx.groups):
        ids = ctx.groups[part]
        if not ids:
            continue
        frame = runner.predict(bundle, ids, ctx.table)
        frame.to_csv(os.path.join(pred_dir, f'{part}_predictions.csv'), index=False)
        metrics[part] = module.score_frame(frame, ctx.n_boot, ctx.seed)
    runner.save(bundle, out_dir)
    record = {**header, 'params': bundle['params'], 'metrics': metrics}
    with open(os.path.join(out_dir, 'best_params.json'), 'w') as f:
        json.dump(record, f, indent=2, default=float)
    return metrics


def update_summary(results_dir, row):
    path = os.path.join(results_dir, 'summary.csv')
    new = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[old['model'] != row['model']]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def summary_row(ctx, name, metric, val_score, metrics, n_trials):
    row = {'model': name, 'task': ctx.task, 'n_complete_trials': n_trials,
           'n_train': len(ctx.groups['train']), 'n_test': len(ctx.groups['test']),
           f'val_{metric}': round(val_score, 4)}
    for part, m in metrics.items():
        if part == 'train':
            continue
        lo, hi = m[f'{metric}_ci95']
        row[f'{part}_{metric}'] = round(m[metric], 4)
        row[f'{part}_{metric}_ci95'] = f'{lo:.3f}-{hi:.3f}'
    return row


def run_model(name, ctx, args):
    module = task_module(ctx.task)
    runner = module.make_runner(ctx, name)
    space = load_space(ctx.task, name, args.search_space)
    out_dir = os.path.join(args.results_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    prune = name == 'sp' and ctx.task == 'classification' and not args.no_prune
    study = open_study(os.path.join(out_dir, 'study.db'), name,
                       args.sampler_seed if args.sampler_seed is not None else ctx.seed, prune)
    done = len(complete_trials(study))
    todo = max(0, args.n_trials - done)
    print(f'\n=== {name} ({ctx.task}): {done} trials complete, {todo} to run ===', flush=True)

    def objective(trial):
        params = suggest(trial, space)
        score = runner.objective(trial, params)
        return score if score == score else float('nan')

    if todo:
        t0 = time.time()
        study.optimize(objective, n_trials=todo, gc_after_trial=True, catch=(ValueError,))
        print(f'[{name}] search finished in {time.time() - t0:.0f} s', flush=True)
    trials = complete_trials(study)
    if not trials:
        raise SystemExit(f'[{name}] no completed trial with a finite validation score')
    best = max(trials, key=lambda t: t.value)
    print(f'[{name}] best validation {runner.metric} {best.value:.4f} (trial {best.number})', flush=True)
    if args.search_only:
        return None

    params = full_params(space, best.params)
    bundle = runner.refit(params, best.user_attrs, ctx.seed)
    header = {'task': ctx.task, 'model': name, 'selection': 'best validation trial',
              'trial': best.number, 'trial_attrs': best.user_attrs,
              f'val_{runner.metric}': best.value, 'n_complete_trials': len(trials),
              'class_names': ctx.class_names,
              'n': {k: len(v) for k, v in ctx.groups.items()}}
    metrics = write_outputs(runner, ctx, bundle, out_dir, header)
    for part, m in metrics.items():
        lo, hi = m[f'{runner.metric}_ci95']
        print(f'[{name}] {part:<10s} {runner.metric} {m[runner.metric]:.3f} (95% CI {lo:.3f}-{hi:.3f}, '
              f'n={m["n"]})', flush=True)
    update_summary(args.results_dir, summary_row(ctx, name, runner.metric, best.value, metrics,
                                                 len(trials)))
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_arguments(ap)
    s = ap.add_argument_group('search')
    s.add_argument('--models', nargs='+', choices=MODELS, default=None,
                   help='default: sp and baseline, plus radiomics when --radiomics-file is given')
    s.add_argument('--n-trials', type=int, default=100, help='trials per model, counting trials already in the stored study (the paper used up to 1,000)')
    s.add_argument('--search-space', help='JSON file overriding the default search ranges (see sp/search.py)')
    s.add_argument('--sampler-seed', type=int, default=None,
                   help='TPE seed (default --seed); give parallel workers different values')
    s.add_argument('--no-prune', action='store_true', help='SP classification: run every trial to its early stop')
    s.add_argument('--search-only', action='store_true',
                   help='search only: no refit and no files besides the study (for parallel workers)')
    args = ap.parse_args(argv)

    warnings.simplefilter('ignore')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    models = args.models or (['sp', 'baseline'] + (['radiomics'] if args.radiomics_file else []))
    if any(m in ('sp', 'baseline') for m in models) and not args.graph_dir:
        ap.error('sp and baseline need --graph-dir')
    if 'radiomics' in models and not args.radiomics_file:
        ap.error('radiomics needs --radiomics-file')

    os.makedirs(args.results_dir, exist_ok=True)
    ctx = build_context(args)
    split_table(ctx.table, ctx.groups).to_csv(os.path.join(args.results_dir, 'split.csv'), index=False)
    print(f'{args.task}: {len(ctx.groups["train"]) + len(ctx.groups["test"])} cases in train + test'
          + (f'; classes {ctx.class_names}' if ctx.class_names else ''))
    print(describe(ctx.table, ctx.groups, args.task, ctx.class_names))
    for name in models:
        run_model(name, ctx, args)
    print(f'\nresults in {args.results_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
