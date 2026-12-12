"""Cohort table and patient-level train / validation / test splits.

The cohort table is a CSV with one row per case (one tumour):

    case_id      required. Names the graph (<graph_dir>/<case_id>.pt), the radiomics row
                 and the image/mask files (<case_id>.nii.gz).
    patient_id   optional (default: case_id). Cases of one patient always stay on the same
                 side of every split.
    label        classification target: integers 0..K-1, or class names (sorted
                 alphabetically to 0..K-1 unless --class-names gives the order).
    time, event  survival target: follow-up time (any unit) and event indicator (1 = event,
                 0 = censored).
    split        optional. 'train', 'val' or 'test' fixes a case's partition; any other value
                 (for example 'external_A') marks an independent cohort that is only scored.

Without a split column, patients are split 7:3 into train/test, stratified by label (or by
event for survival); 20% of the training patients are then held out as the validation set
used for hyperparameter search and early stopping. These are the proportions used in the
paper (seed 42). The split is drawn on the full table before any case is dropped for
missing features, so one failed case does not move the other patients between partitions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TEST_SIZE = 0.3
VAL_SIZE = 0.2
SEED = 42
CORE = ('fit', 'val', 'train', 'test')


def load_cohort(path, task, label_column='label', time_column='time', event_column='event',
                patient_column='patient_id', split_column='split', class_names=None):
    """Return (table indexed by case_id, class_names or None).

    The table has the columns patient_id, split (may be empty) and either label (int) or
    time and event.
    """
    raw = pd.read_csv(path, dtype={'case_id': str, patient_column: str})
    if 'case_id' not in raw.columns:
        raise ValueError(f'{path}: needs a case_id column')
    if raw['case_id'].duplicated().any():
        dup = raw.loc[raw['case_id'].duplicated(), 'case_id'].tolist()[:5]
        raise ValueError(f'{path}: duplicated case_id values, e.g. {dup}')
    table = pd.DataFrame(index=raw['case_id'].astype(str))
    table.index.name = 'case_id'
    table['patient_id'] = (raw[patient_column].astype(str).values if patient_column in raw.columns
                           else table.index.values)
    table['split'] = (raw[split_column].fillna('').astype(str).str.strip().values
                      if split_column in raw.columns else '')

    if task == 'classification':
        if label_column not in raw.columns:
            raise ValueError(f'{path}: needs a {label_column!r} column for classification')
        values = raw[label_column]
        keep = values.notna().values
        table, values = table[keep], values[keep]
        if class_names is None:
            if pd.api.types.is_numeric_dtype(values):
                codes = values.astype(int).to_numpy()
                class_names = [str(k) for k in range(codes.max() + 1)]
            else:
                class_names = sorted(values.astype(str).unique())
        if pd.api.types.is_numeric_dtype(values):
            codes = values.astype(int).to_numpy()
        else:
            lookup = {name: k for k, name in enumerate(class_names)}
            unknown = sorted(set(values.astype(str)) - set(lookup))
            if unknown:
                raise ValueError(f'labels {unknown} are not in --class-names {class_names}')
            codes = values.astype(str).map(lookup).to_numpy()
        if codes.min() < 0 or codes.max() >= len(class_names):
            raise ValueError(f'labels must be 0..{len(class_names) - 1}')
        table['label'] = codes.astype(int)
    elif task == 'survival':
        for column in (time_column, event_column):
            if column not in raw.columns:
                raise ValueError(f'{path}: needs a {column!r} column for survival')
        time = pd.to_numeric(raw[time_column], errors='coerce').to_numpy()
        event = pd.to_numeric(raw[event_column], errors='coerce').to_numpy()
        keep = np.isfinite(time) & np.isfinite(event) & (time > 0)
        dropped = int((~keep).sum())
        if dropped:
            print(f'cohort: {dropped} cases without a usable (time > 0, event) pair are dropped')
        table = table[keep]
        table['time'] = time[keep].astype(float)
        table['event'] = event[keep].astype(int)
        class_names = None
    else:
        raise ValueError(f'task must be classification or survival, not {task!r}')
    return table, class_names


def _strata(table, ids, task):
    """One stratum per patient: modal label (classification) or any event (survival)."""
    sub = table.loc[ids]
    if task == 'classification':
        return sub.groupby('patient_id')['label'].agg(lambda s: s.value_counts().idxmax())
    return sub.groupby('patient_id')['event'].max()


def patient_split(table, ids, size, task, seed=SEED):
    """Stratified split over patients; returns (kept_ids, held_out_ids), both sorted."""
    from sklearn.model_selection import train_test_split
    per_patient = _strata(table, ids, task)
    counts = per_patient.value_counts()
    stratify = per_patient.values if len(counts) > 1 and counts.min() >= 2 else None
    a, b = train_test_split(per_patient.index.tolist(), test_size=size, random_state=seed,
                            stratify=stratify)
    a, b = set(a), set(b)
    patients = table.loc[ids, 'patient_id']
    return (sorted(patients.index[patients.isin(a)]), sorted(patients.index[patients.isin(b)]))


def make_split(table, task, test_size=TEST_SIZE, val_size=VAL_SIZE, seed=SEED):
    """Partition the cohort into fit / val / train (= fit + val) / test / external cohorts."""
    split = table['split']
    per_patient = split.groupby(table['patient_id']).nunique()
    mixed = per_patient[per_patient > 1]
    if len(mixed):
        raise ValueError(f'{len(mixed)} patients have cases in more than one split value, '
                         f'e.g. {mixed.index[0]}; all cases of a patient need the same split')
    test = sorted(split.index[split == 'test'])
    marked_val = sorted(split.index[split == 'val'])
    marked_train = sorted(split.index[split == 'train'])
    extra_names = sorted(set(split[split != '']) - {'train', 'val', 'test'})
    extra = {name: sorted(split.index[split == name]) for name in extra_names}
    unassigned = sorted(split.index[split == ''])

    if not test:                                    # draw the test set from the rest
        pool = marked_train + unassigned
        train, test = patient_split(table, pool, test_size, task, seed)
        train = sorted(set(train) | set(marked_val))
    else:
        train = sorted(set(marked_train) | set(marked_val) | set(unassigned))
    if marked_val:
        val = marked_val
        fit = sorted(set(train) - set(val))
    else:
        fit, val = patient_split(table, train, val_size, task, seed)
    groups = {'fit': fit, 'val': val, 'train': sorted(set(fit) | set(val)), 'test': test}
    for name, ids in extra.items():
        if name in groups:
            raise ValueError(f'split name {name!r} is reserved')
        groups[name] = ids
    return groups


def restrict(groups, available):
    """Keep only the cases that have every input the models need."""
    available = set(available)
    return {name: [c for c in ids if c in available] for name, ids in groups.items()}


def check_classes(table, groups, n_classes):
    for name in ('fit', 'val', 'test'):
        present = set(table.loc[groups[name], 'label'].astype(int))
        missing = sorted(set(range(n_classes)) - present)
        if missing:
            raise ValueError(f'the {name} split has no case of class(es) {missing}; '
                             'use a larger cohort or set the split column by hand')


def check_events(table, groups):
    for name in ('fit', 'val'):
        if int(table.loc[groups[name], 'event'].sum()) < 2:
            raise ValueError(f'the {name} split has fewer than 2 events; a C-index cannot be '
                             'computed')


def split_table(table, groups):
    """Long table case_id, patient_id, partition (fit/val/test/external names)."""
    rows = []
    for name, ids in groups.items():
        if name == 'train':
            continue
        rows += [(c, table.at[c, 'patient_id'], name) for c in ids]
    return pd.DataFrame(rows, columns=['case_id', 'patient_id', 'partition']).sort_values(
        ['partition', 'case_id'])


def describe(table, groups, task, class_names=None):
    lines = []
    for name, ids in groups.items():
        if task == 'classification':
            counts = np.bincount(table.loc[ids, 'label'].astype(int), minlength=len(class_names))
            detail = ', '.join(f'{c}={n}' for c, n in zip(class_names, counts))
        else:
            detail = f'events={int(table.loc[ids, "event"].sum())}'
        n_pat = table.loc[ids, 'patient_id'].nunique()
        lines.append(f'  {name:<10s} {len(ids):5d} cases ({n_pat} patients; {detail})')
    return '\n'.join(lines)
