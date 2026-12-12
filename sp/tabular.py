"""Preprocessing of tabular features (radiomics, pooled TAP-CT) for the linear models.

Radiomics models keep fewer selected features than 10% of the training cases. Features are
first standardised, near-duplicates (absolute Pearson correlation above a searched
threshold) are dropped, and if more remain than the budget allows they are ranked by their
univariate association with the target on the training cases only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_CASE_RATIO = 0.10


def feature_budget(n_train, ratio=FEATURE_CASE_RATIO):
    """Largest feature count strictly below ratio * n_train."""
    limit = ratio * int(n_train)
    budget = int(np.ceil(limit)) - 1 if float(limit).is_integer() else int(np.floor(limit))
    return max(1, budget)


def _cindex(time, event, risk):
    from sksurv.metrics import concordance_index_censored
    return float(concordance_index_censored(np.asarray(event).astype(bool), np.asarray(time),
                                            np.asarray(risk))[0])


def univariate_rank(scaled, columns, target):
    """Columns by decreasing univariate association with the target.

    target is a label vector (between/within-class variance ratio) or a (time, event)
    pair (|C-index - 0.5|).
    """
    strength = {}
    if isinstance(target, tuple):
        time, event = (np.asarray(v) for v in target)
        for column in columns:
            try:
                strength[column] = abs(_cindex(time, event, scaled[column].to_numpy()) - 0.5)
            except Exception:
                strength[column] = 0.0
    else:
        y = np.asarray(target)
        for column in columns:
            v = scaled[column].to_numpy()
            groups = [v[y == k] for k in np.unique(y)]
            between = sum(len(g) * (g.mean() - v.mean()) ** 2 for g in groups if len(g))
            within = sum(((g - g.mean()) ** 2).sum() for g in groups if len(g))
            strength[column] = between / within if within > 1e-12 else 0.0
    return sorted(columns, key=lambda c: (-strength[c], c))


def drop_correlated(scaled, columns, threshold, method='any'):
    """Drop near-duplicate columns (absolute Pearson correlation above threshold).

    method 'any'    drops a column correlated with ANY earlier column (classification models);
    method 'greedy' drops a column only if it is correlated with an earlier KEPT column
                    (survival models).
    """
    if threshold is None or len(columns) < 2:
        return list(columns)
    corr = np.abs(np.corrcoef(scaled[columns].to_numpy(), rowvar=False))
    if method == 'any':
        upper = np.triu(corr, k=1)
        return [c for j, c in enumerate(columns) if not (upper[:j, j] > threshold).any()]
    kept_idx = []
    for i in range(len(columns)):
        if all(corr[i, j] <= threshold for j in kept_idx):
            kept_idx.append(i)
    return [columns[i] for i in kept_idx]


def fit_preprocessor(frame, corr_threshold=None, max_features=None, target=None,
                     corr_method='any'):
    """Median imputation, standardisation, correlation filter and feature budget.

    Fitted on the training cases only; apply to any split with transform().
    """
    x = frame.replace([np.inf, -np.inf], np.nan).astype(float)
    medians = x.median(axis=0).fillna(0.0)
    x = x.fillna(medians)
    good = x.columns[x.std(axis=0) > 1e-8].tolist()
    scaler = StandardScaler().fit(x[good])
    scaled = pd.DataFrame(scaler.transform(x[good]), columns=good, index=x.index)
    keep = drop_correlated(scaled, good, corr_threshold, corr_method)
    if max_features is not None and len(keep) > max_features:
        if target is None:
            raise ValueError('max_features needs the target for the univariate ranking')
        ranked = set(univariate_rank(scaled, keep, target)[:max_features])
        keep = [c for c in keep if c in ranked]
    return {'medians': medians, 'columns': good, 'keep': keep, 'scaler': scaler}


def transform(frame, prep):
    x = frame.replace([np.inf, -np.inf], np.nan).astype(float)
    x = x.reindex(columns=prep['columns']).fillna(prep['medians'])
    scaled = pd.DataFrame(prep['scaler'].transform(x), columns=prep['columns'], index=x.index)
    return scaled[prep['keep']].to_numpy(dtype=np.float32)


def read_feature_table(path):
    frame = pd.read_csv(path, dtype={'case_id': str}).set_index('case_id')
    frame.index = frame.index.astype(str)
    return frame.select_dtypes(include=[np.number])
