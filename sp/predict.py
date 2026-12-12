"""Apply a trained model to new cases.

    python -m sp.predict --model-dir results/my_task/sp --graph-dir new_graphs --out predictions.csv

--model-dir is a model folder written by sp.train (it holds model.pt or model.joblib).
SP and Baseline read the tumour graphs (--graph-dir); Radiomics reads a PyRadiomics table
(--radiomics-file) extracted with the same settings. By default every case in the input is
predicted; --cases or --cohort restricts the set. If --cohort has the target columns
(label, or time and event), the predictions are also scored.

New cases must be processed exactly like the training cases: same resampling, same
TAP-CT revision, same graph construction.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import pandas as pd
import torch

from . import classification, survival
from .data import available_graphs
from .tabular import read_feature_table


def model_task(model_dir):
    if os.path.exists(os.path.join(model_dir, 'model.pt')):
        return torch.load(os.path.join(model_dir, 'model.pt'), map_location='cpu', weights_only=False)['task']
    return joblib.load(os.path.join(model_dir, 'model.joblib'))['task']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--graph-dir')
    ap.add_argument('--radiomics-file')
    ap.add_argument('--cases', nargs='+', help='case IDs to predict (default: all available)')
    ap.add_argument('--cohort', help='optional cohort CSV: restricts the cases and, with targets, scores them')
    ap.add_argument('--label-column', default='label')
    ap.add_argument('--time-column', default='time')
    ap.add_argument('--event-column', default='event')
    ap.add_argument('--out', required=True, help='output CSV')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--max-nodes', type=int, default=None, help='override the graph subsampling cap')
    args = ap.parse_args(argv)

    task = model_task(args.model_dir)
    features = read_feature_table(args.radiomics_file) if args.radiomics_file else None
    if args.cases:
        cases = [str(c) for c in args.cases]
    elif args.cohort:
        cases = pd.read_csv(args.cohort, dtype={'case_id': str})['case_id'].tolist()
    elif args.graph_dir:
        cases = sorted(available_graphs(args.graph_dir))
    elif features is not None:
        cases = sorted(features.index)
    else:
        ap.error('give --graph-dir or --radiomics-file')
    module = classification if task == 'classification' else survival
    frame = module.predict_saved(args.model_dir, cases, graph_dir=args.graph_dir, features=features,
                                 device=args.device, max_nodes=args.max_nodes)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f'{len(frame)} of {len(cases)} cases predicted -> {args.out}')

    if args.cohort:
        cohort = pd.read_csv(args.cohort, dtype={'case_id': str}).set_index('case_id')
        targets = ([args.label_column] if task == 'classification'
                   else [args.time_column, args.event_column])
        if all(c in cohort.columns for c in targets):
            scored = frame.copy()
            if task == 'classification':
                names = [c[len('prob_'):] for c in frame.columns if c.startswith('prob_')]
                labels = cohort.loc[frame['case_id'], args.label_column]
                if not pd.api.types.is_numeric_dtype(labels):
                    labels = labels.astype(str).map({n: k for k, n in enumerate(names)})
                keep = labels.notna().to_numpy()
                scored = scored[keep]
                scored['true_label'] = labels[keep].to_numpy(dtype=int)
            else:
                time = pd.to_numeric(cohort.loc[frame['case_id'], args.time_column], errors='coerce')
                event = pd.to_numeric(cohort.loc[frame['case_id'], args.event_column], errors='coerce')
                keep = (time.notna() & event.notna() & (time > 0)).to_numpy()
                scored = scored[keep]
                scored['time'] = time[keep].to_numpy(dtype=float)
                scored['event'] = event[keep].to_numpy(dtype=int)
            print(json.dumps(module.score_frame(scored), indent=2, default=float))
        else:
            print(f'--cohort has no {targets} column(s): predictions are not scored')
    return 0


if __name__ == '__main__':
    sys.exit(main())
