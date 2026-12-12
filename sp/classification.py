"""Classification models: SP, Baseline and Radiomics.

    sp         SP graph network with a classification head; class-weighted cross-entropy
               (optionally focal loss), AdamW, early stopping on validation ROC-AUC
    baseline   elastic-net logistic regression on the tumour-pooled TAP-CT features
    radiomics  elastic-net logistic regression on PyRadiomics features, with fewer selected
               features than 10% of the training cases

Each runner scores a hyperparameter configuration on the validation split (fit on 'fit',
score on 'val'), refits a configuration on the whole training split, and predicts any set
of cases. Validation ROC-AUC is one-vs-rest macro-averaged when there are more than two
classes.
"""
from __future__ import annotations

import gc
import os

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from .data import graph_loader, pooled_features
from .metrics import bootstrap_ci, classification_metrics, roc_auc
from .model import FocalLoss, build_model
from .tabular import feature_budget, fit_preprocessor, transform


def class_weights(y, n_classes):
    counts = np.bincount(np.asarray(y, dtype=int), minlength=n_classes).astype(np.float32)
    return torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)


def prediction_frame(case_ids, probabilities, class_names, table=None):
    probabilities = np.asarray(probabilities)
    pred = probabilities.argmax(axis=1)
    frame = pd.DataFrame({'case_id': list(case_ids)})
    if table is not None and 'label' in table.columns:
        y = table.loc[list(case_ids), 'label'].to_numpy(dtype=int)
        frame['true_label'] = y
        frame['true_class'] = [class_names[k] for k in y]
    frame['pred_label'] = pred
    frame['pred_class'] = [class_names[k] for k in pred]
    for k, name in enumerate(class_names):
        frame[f'prob_{name}'] = probabilities[:, k]
    return frame


def score_frame(frame, n_boot=1000, seed=0):
    prob_cols = [c for c in frame.columns if c.startswith('prob_')]
    y = frame['true_label'].to_numpy(dtype=int)
    p = frame[prob_cols].to_numpy(dtype=float)
    out = classification_metrics(y, p)
    out['roc_auc_ci95'] = list(bootstrap_ci(lambda idx: roc_auc(y[idx], p[idx]), len(y), n_boot, seed))
    out['n'] = int(len(y))
    return out


# ── SP ────────────────────────────────────────────────────────────────────────

class SPRunner:
    name = 'sp'
    metric = 'roc_auc'
    model_file = 'model.pt'

    def __init__(self, ctx):
        self.ctx = ctx
        self.n_classes = len(ctx.class_names)
        self.in_dim = ctx.in_dim

    def _loader(self, ids, params, shuffle):
        c = self.ctx
        return graph_loader(ids, c.table, c.graph_dir, 'classification', int(params['batch_size']),
                            shuffle, max_nodes=int(params.get('max_nodes', c.max_nodes)),
                            cache=c.cache_graphs, balanced=shuffle and c.balanced_sampler)

    def _criterion(self, params, ids):
        y = self.ctx.table.loc[ids, 'label'].to_numpy(dtype=int)
        w = class_weights(y, self.n_classes).to(self.ctx.device)
        if params.get('loss', 'ce') == 'focal':
            return FocalLoss(gamma=float(params.get('focal_gamma', 2.0)), weight=w)
        return nn.CrossEntropyLoss(weight=w)

    def _new_model(self, params, seed):
        torch.manual_seed(seed)
        return build_model('classification', self.in_dim, params, self.n_classes).to(self.ctx.device)

    def _epoch(self, model, loader, criterion, optimizer):
        model.train()
        device = self.ctx.device
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch.x, batch.edge_index, batch.edge_attr, batch.batch), batch.y)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    @torch.no_grad()
    def _probabilities(self, model, loader):
        model.eval()
        out, ids = [], []
        for batch in loader:
            batch = batch.to(self.ctx.device)
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
            ids.extend(list(batch.case_id))
        return np.concatenate(out), ids

    def objective(self, trial, params):
        """Train on 'fit' with early stopping on validation ROC-AUC; returns the best score."""
        c = self.ctx
        fit, val = c.groups['fit'], c.groups['val']
        try:
            model = self._new_model(params, c.seed)
            criterion = self._criterion(params, fit)
            optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'],
                                          weight_decay=params['weight_decay'])
            fit_loader = self._loader(fit, params, True)
            val_loader = self._loader(val, params, False)
            best, best_epoch, waited = -np.inf, 0, 0
            for epoch in range(1, c.max_epochs + 1):
                self._epoch(model, fit_loader, criterion, optimizer)
                prob, ids = self._probabilities(model, val_loader)
                score = roc_auc(c.table.loc[ids, 'label'].to_numpy(dtype=int), prob)
                if trial is not None:
                    trial.report(score if score == score else 0.0, epoch)
                    if epoch >= max(10, c.min_epochs) and trial.should_prune():
                        raise optuna.TrialPruned()
                if epoch < c.min_epochs:
                    continue
                if score > best:
                    best, best_epoch, waited = score, epoch, 0
                else:
                    waited += 1
                    if waited >= c.patience:
                        break
            if best_epoch == 0:
                raise optuna.TrialPruned('no finite validation ROC-AUC')
            if trial is not None:
                trial.set_user_attr('best_epoch', int(best_epoch))
            return float(best)
        except torch.cuda.OutOfMemoryError as exc:
            raise optuna.TrialPruned(f'CUDA out of memory: {exc}')
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def refit(self, params, attrs, seed):
        """Train on the whole training split for the best trial's number of epochs."""
        c = self.ctx
        epochs = int(attrs.get('best_epoch', c.max_epochs))
        train = c.groups['train']
        model = self._new_model(params, seed)
        criterion = self._criterion(params, train)
        optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'],
                                      weight_decay=params['weight_decay'])
        loader = self._loader(train, params, True)
        for _ in range(max(1, epochs)):
            self._epoch(model, loader, criterion, optimizer)
        return {'model': model, 'params': params, 'epochs': epochs}

    def predict(self, bundle, ids, table=None):
        prob, kept = self._probabilities(bundle['model'], self._loader(ids, bundle['params'], False))
        return prediction_frame(kept, prob, self.ctx.class_names, table)

    def save(self, bundle, out_dir):
        torch.save({'state_dict': bundle['model'].state_dict(), 'task': 'classification',
                    'model': 'sp', 'in_dim': self.in_dim, 'n_classes': self.n_classes,
                    'class_names': self.ctx.class_names, 'params': bundle['params'],
                    'epochs': bundle['epochs']}, os.path.join(out_dir, self.model_file))


# ── Baseline and Radiomics: elastic-net logistic regression ──────────────────

class TabularRunner:
    metric = 'roc_auc'
    model_file = 'model.joblib'

    def __init__(self, ctx, name):
        self.ctx = ctx
        self.name = name
        self.frame = ctx.features if name == 'radiomics' else ctx.pooled_frame()

    def _logistic(self, params, seed):
        return LogisticRegression(C=params['C'], solver='saga', penalty='elasticnet',
                                  l1_ratio=params['l1_ratio'], class_weight='balanced',
                                  max_iter=3000, tol=1e-3, random_state=seed)

    def _fit(self, params, ids, seed):
        y = self.ctx.table.loc[ids, 'label'].to_numpy(dtype=int)
        radiomics = self.name == 'radiomics'
        prep = fit_preprocessor(self.frame.loc[ids],
                                params.get('corr_threshold') if radiomics else None,
                                max_features=feature_budget(len(ids)) if radiomics else None,
                                target=y, corr_method='any')
        estimator = self._logistic(params, seed).fit(transform(self.frame.loc[ids], prep), y)
        return {'estimator': estimator, 'prep': prep, 'params': params}

    def objective(self, trial, params):
        c = self.ctx
        bundle = self._fit(params, c.groups['fit'], c.seed)
        val = c.groups['val']
        prob = bundle['estimator'].predict_proba(transform(self.frame.loc[val], bundle['prep']))
        if trial is not None:
            trial.set_user_attr('n_features', len(bundle['prep']['keep']))
        return roc_auc(c.table.loc[val, 'label'].to_numpy(dtype=int), prob)

    def refit(self, params, attrs, seed):
        return self._fit(params, self.ctx.groups['train'], seed)

    def predict(self, bundle, ids, table=None):
        ids = [c for c in ids if c in self.frame.index]
        prob = bundle['estimator'].predict_proba(transform(self.frame.loc[ids], bundle['prep']))
        return prediction_frame(ids, prob, self.ctx.class_names, table)

    def save(self, bundle, out_dir):
        joblib.dump({**bundle, 'task': 'classification', 'model': self.name,
                     'class_names': self.ctx.class_names},
                    os.path.join(out_dir, self.model_file))


def make_runner(ctx, name):
    return SPRunner(ctx) if name == 'sp' else TabularRunner(ctx, name)


# ── Applying a saved model to new cases ──────────────────────────────────────

def predict_saved(model_dir, case_ids, graph_dir=None, features=None, device='cpu', max_nodes=None):
    if os.path.exists(os.path.join(model_dir, 'model.pt')):
        ckpt = torch.load(os.path.join(model_dir, 'model.pt'), map_location=device, weights_only=False)
        params = dict(ckpt['params'])
        if max_nodes:
            params['max_nodes'] = max_nodes
        model = build_model('classification', ckpt['in_dim'], params, ckpt['n_classes'])
        model.load_state_dict(ckpt['state_dict'])
        model.to(device).eval()
        loader = graph_loader(case_ids, None, graph_dir, 'classification', int(params['batch_size']),
                              False, max_nodes=int(params.get('max_nodes', 15000)))
        probs, ids = [], []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                probs.append(torch.softmax(logits, dim=1).cpu().numpy())
                ids.extend(list(batch.case_id))
        return prediction_frame(ids, np.concatenate(probs), ckpt['class_names'])
    bundle = joblib.load(os.path.join(model_dir, 'model.joblib'))
    if bundle['model'] == 'baseline':
        matrix, ids = pooled_features(graph_dir, case_ids)
        frame = pd.DataFrame(matrix, index=ids, columns=[f'tap_{k}' for k in range(matrix.shape[1])])
    else:
        ids = [c for c in case_ids if c in features.index]
        frame = features.loc[ids]
    prob = bundle['estimator'].predict_proba(transform(frame, bundle['prep']))
    return prediction_frame(ids, prob, bundle['class_names'])
