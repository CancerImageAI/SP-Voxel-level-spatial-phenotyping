#!/usr/bin/env python3
"""SP demo on synthetic tumours (CPU only).

    python demo/run_demo.py                      # classification and survival
    python demo/run_demo.py --task classification

Runs the repository's command-line steps, in order, on synthetic data:
  1. demo/make_synthetic_data.py  voxel feature maps, tumour masks, cohort table and a
                                  stand-in radiomics table
  2. python -m sp.build_graphs    tumour voxel graphs
  3. python -m sp.train           Optuna search on the validation split, refit on the
                                  training split and test predictions, for SP, Baseline and
                                  Radiomics (classification: ROC-AUC; survival: C-index).
                                  SP searches a smaller space (search_space_demo.json: up to
                                  64 hidden units and 3 layers) so that it runs on a CPU
  4. python -m sp.compare         SP vs Baseline on the test split: paired bootstrap 95% CIs
                                  and paired permutation test
  5. python -m sp.predict         the trained SP model applied to cases again, as for new data

The synthetic signal is spatial only (see make_synthetic_data.py): SP should be well above
chance, and Baseline and Radiomics near chance. This checks that the code runs and that
the graph model uses voxel neighbourhoods. It says nothing about performance on CT.
Each command and its log are saved under demo_output/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def run(cmd, log_path, env):
    with open(log_path, 'w') as log:
        log.write('$ ' + ' '.join(cmd) + '\n\n')
        log.flush()
        done = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env)
    if done.returncode:
        print(open(log_path).read()[-3000:])
        raise SystemExit(f'failed: {" ".join(cmd)} (log: {log_path})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(REPO, 'demo_output'))
    ap.add_argument('--task', choices=('classification', 'survival', 'both'), default='both')
    ap.add_argument('--n-cases', type=int, default=160)
    ap.add_argument('--sp-trials', type=int, default=6)
    ap.add_argument('--linear-trials', type=int, default=30)
    ap.add_argument('--max-epochs', type=int, default=25)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--min-epochs', type=int, default=5,
                    help='SP: no early stop before this epoch (the synthetic validation set saturates early)')
    ap.add_argument('--cpu-threads', type=int, default=4)
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': str(args.cpu_threads),
           'PYTHONWARNINGS': 'ignore'}
    py = sys.executable
    logs = os.path.join(out, 'logs')
    os.makedirs(logs)
    timings, summary = {}, {}

    t0 = time.time()
    run([py, os.path.join(HERE, 'make_synthetic_data.py'), '--out', out, '--n-cases', str(args.n_cases)],
        os.path.join(logs, '1_synthetic_data.log'), env)
    run([py, '-m', 'sp.build_graphs', '--feature-dir', os.path.join(out, 'feature_visualization'),
         '--output-dir', os.path.join(out, 'graphs')], os.path.join(logs, '2_build_graphs.log'), env)
    timings['data_and_graphs_s'] = time.time() - t0
    print(f'[1-2] {args.n_cases} synthetic tumours and their voxel graphs ({timings["data_and_graphs_s"]:.0f} s)')

    tasks = ['classification', 'survival'] if args.task == 'both' else [args.task]
    for task in tasks:
        t0 = time.time()
        results = os.path.join(out, 'results', task)
        common = [py, '-m', 'sp.train', '--task', task, '--cohort', os.path.join(out, 'cohort.csv'),
                  '--graph-dir', os.path.join(out, 'graphs'),
                  '--radiomics-file', os.path.join(out, 'radiomics_stats.csv'),
                  '--results-dir', results, '--device', 'cpu', '--cpu-threads', str(args.cpu_threads),
                  '--max-epochs', str(args.max_epochs), '--patience', str(args.patience), '--cache-graphs',
                  '--search-space', os.path.join(HERE, 'search_space_demo.json')]
        run(common + ['--models', 'baseline', 'radiomics', '--n-trials', str(args.linear_trials)],
            os.path.join(logs, f'3_{task}_baseline_radiomics.log'), env)
        run(common + ['--models', 'sp', '--n-trials', str(args.sp_trials), '--min-epochs', str(args.min_epochs)],
            os.path.join(logs, f'3_{task}_sp.log'), env)
        cmp_json = os.path.join(results, 'sp_vs_baseline.json')
        run([py, '-m', 'sp.compare', os.path.join(results, 'sp', 'predictions', 'test_predictions.csv'),
             os.path.join(results, 'baseline', 'predictions', 'test_predictions.csv'),
             '--names', 'SP', 'Baseline', '--json', cmp_json], os.path.join(logs, f'4_{task}_compare.log'), env)
        run([py, '-m', 'sp.predict', '--model-dir', os.path.join(results, 'sp'),
             '--graph-dir', os.path.join(out, 'graphs'), '--cohort', os.path.join(out, 'cohort.csv'),
             '--out', os.path.join(results, 'sp_all_cases.csv'), '--device', 'cpu'],
            os.path.join(logs, f'5_{task}_predict.log'), env)
        timings[f'{task}_s'] = time.time() - t0

        metric = 'roc_auc' if task == 'classification' else 'cindex'
        models = {}
        for name in ('baseline', 'radiomics', 'sp'):
            record = json.load(open(os.path.join(results, name, 'best_params.json')))
            m = record['metrics']['test']
            models[name] = {f'test_{metric}': m[metric], 'ci95': m[f'{metric}_ci95'],
                            f'val_{metric}': record[f'val_{metric}']}
        comparison = json.load(open(cmp_json))
        summary[task] = {'metric': metric, 'n_test': comparison['n'], 'models': models,
                         'sp_minus_baseline': comparison['difference'],
                         'permutation_p': comparison['permutation_p']}
        label = 'ROC-AUC' if task == 'classification' else 'C-index'
        print(f'\n=== {task} (synthetic test split, n = {comparison["n"]}; {label}) ===')
        for name, display in (('baseline', 'Baseline'), ('radiomics', 'Radiomics'), ('sp', 'SP')):
            m = models[name]
            print(f'  {display:<10s} {m[f"test_{metric}"]:.3f}   bootstrap 95% CI '
                  f'{m["ci95"][0]:.3f}-{m["ci95"][1]:.3f}')
        d = comparison['difference']
        print(f'  SP - Baseline: {d["value"]:+.3f} (95% CI {d["ci95"][0]:+.3f} to {d["ci95"][1]:+.3f}); '
              f'paired permutation P = {comparison["permutation_p"]:.2g}   ({timings[f"{task}_s"]:.0f} s)')

    summary['timings_s'] = {k: round(v, 1) for k, v in timings.items()}
    summary['total_s'] = round(sum(timings.values()), 1)
    with open(os.path.join(out, 'demo_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\ntotal {summary["total_s"]:.0f} s; outputs and logs in {out}')


if __name__ == '__main__':
    main()
