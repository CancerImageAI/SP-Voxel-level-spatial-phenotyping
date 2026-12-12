"""Hyperparameter search spaces and Optuna studies.

A search space maps each hyperparameter to one of
    [a, b, c]                                     categorical choice
    {"low": x, "high": y}                         float, uniform
    {"low": x, "high": y, "log": true}            float, log-uniform
    {"low": 2, "high": 5, "type": "int"}          integer
    value                                         fixed (not searched)

The defaults below are the ranges used for most tasks in the paper. --search-space
FILE.json overrides them per model, for example
    {"sp": {"hidden_dim": [64, 128, 256], "gnn_type": "gine"}, "baseline": {"C": {"low": 0.01, "high": 10, "log": true}}}
Keys that are not given keep their default.
"""
from __future__ import annotations

import copy
import json

import optuna

DEFAULT_SPACES = {
    'classification': {
        'sp': {'hidden_dim': [64, 128],
               'num_layers': {'low': 2, 'high': 5, 'type': 'int'},
               'dropout': {'low': 0.1, 'high': 0.6},
               'lr': {'low': 1e-5, 'high': 3e-3, 'log': True},
               'weight_decay': {'low': 1e-5, 'high': 1e-2, 'log': True},
               'batch_size': [2, 4],
               'gnn_type': 'gine',
               'loss': 'ce'},
        'baseline': {'C': {'low': 1e-3, 'high': 1e2, 'log': True},
                     'l1_ratio': {'low': 0.0, 'high': 1.0}},
        'radiomics': {'C': {'low': 1e-3, 'high': 1e2, 'log': True},
                      'l1_ratio': {'low': 0.0, 'high': 1.0},
                      'corr_threshold': {'low': 0.80, 'high': 0.98}},
    },
    'survival': {
        'sp': {'hidden_dim': [64, 128],
               'num_layers': {'low': 2, 'high': 5, 'type': 'int'},
               'dropout': {'low': 0.1, 'high': 0.6},
               'lr': {'low': 1e-5, 'high': 5e-3, 'log': True},
               'weight_decay': {'low': 1e-5, 'high': 1e-2, 'log': True},
               'batch_size': [8, 16],
               'gnn_type': 'gine'},
        'baseline': {'lr': {'low': 1e-4, 'high': 1e-1, 'log': True},
                     'weight_decay': {'low': 1e-6, 'high': 1e-1, 'log': True}},
        'radiomics': {'corr_threshold': {'low': 0.80, 'high': 0.95},
                      'l1_ratio': {'low': 0.5, 'high': 1.0},
                      'n_alphas': [50, 100]},
    },
}


def load_space(task, model, path=None):
    space = copy.deepcopy(DEFAULT_SPACES[task][model])
    if path:
        with open(path) as f:
            override = json.load(f)
        space.update(override.get(model, {}))
    return space


def _is_range(spec):
    return isinstance(spec, dict) and 'low' in spec and 'high' in spec


def suggest(trial, space):
    params = {}
    for name, spec in space.items():
        if isinstance(spec, list):
            params[name] = trial.suggest_categorical(name, spec)
        elif _is_range(spec):
            if spec.get('type') == 'int':
                params[name] = trial.suggest_int(name, int(spec['low']), int(spec['high']),
                                                 step=int(spec.get('step', 1)),
                                                 log=bool(spec.get('log', False)))
            else:
                params[name] = trial.suggest_float(name, float(spec['low']), float(spec['high']),
                                                   log=bool(spec.get('log', False)))
        else:
            params[name] = spec
    return params


def full_params(space, trial_params):
    """Searched values of a trial plus the fixed values of the space."""
    params = {k: v for k, v in space.items() if not isinstance(v, list) and not _is_range(v)}
    params.update(trial_params)
    return params


def open_study(path, name, seed, prune, warmup=10):
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=warmup) if prune
              else optuna.pruners.NopPruner())
    return optuna.create_study(study_name=name, storage=f'sqlite:///{path}', load_if_exists=True,
                               direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed),
                               pruner=pruner)


def complete_trials(study):
    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
            and t.value is not None and t.value == t.value]
