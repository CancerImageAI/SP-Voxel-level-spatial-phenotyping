"""Performance metrics: ROC-AUC (one-vs-rest macro for more than two classes) and C-index."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)


def roc_auc(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    n_classes = probabilities.shape[1]
    if len(np.unique(y_true)) < 2:
        return float('nan')
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, probabilities[:, 1]))
        if len(np.unique(y_true)) < n_classes:
            return float('nan')
        return float(roc_auc_score(y_true, probabilities, labels=np.arange(n_classes),
                                   multi_class='ovr', average='macro'))
    except ValueError:
        return float('nan')


def classification_metrics(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    pred = probabilities.argmax(axis=1)
    n_classes = probabilities.shape[1]
    out = {'roc_auc': roc_auc(y_true, probabilities),
           'accuracy': float(accuracy_score(y_true, pred)),
           'balanced_accuracy': float(balanced_accuracy_score(y_true, pred)),
           'macro_f1': float(f1_score(y_true, pred, average='macro', zero_division=0))}
    try:
        if n_classes == 2:
            out['pr_auc'] = float(average_precision_score(y_true, probabilities[:, 1]))
        else:
            out['pr_auc'] = float(average_precision_score(np.eye(n_classes, dtype=int)[y_true],
                                                          probabilities, average='macro'))
    except ValueError:
        out['pr_auc'] = float('nan')
    return out


def cindex(time, event, risk):
    """Harrell's C-index; risk is higher for a worse prognosis."""
    from sksurv.metrics import concordance_index_censored
    return float(concordance_index_censored(np.asarray(event).astype(bool), np.asarray(time),
                                            np.asarray(risk))[0])


def bootstrap_ci(metric, n, n_boot=1000, seed=0):
    """Percentile 95% CI of metric(idx) over case-level bootstrap replicates."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            v = metric(idx)
        except Exception:
            continue
        if v == v:
            values.append(v)
    if not values:
        return float('nan'), float('nan')
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def survival_metrics(time, event, risk, n_boot=1000, seed=0):
    time, event, risk = (np.asarray(v) for v in (time, event, risk))

    def metric(idx):
        if event[idx].sum() < 2 or len(np.unique(time[idx])) < 2:
            return float('nan')
        return cindex(time[idx], event[idx], risk[idx])

    lo, hi = bootstrap_ci(metric, len(time), n_boot, seed)
    return {'cindex': cindex(time, event, risk) if event.sum() >= 1 else float('nan'),
            'cindex_ci95': [lo, hi], 'n': int(len(time)), 'events': int(event.sum())}
