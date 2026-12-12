"""Survival models: SP, Baseline and Radiomics, all Cox proportional-hazards models.

    sp         SP graph network with a Cox head (one log-risk per tumour), trained with the
               Cox partial likelihood (TorchSurv), AdamW, early stopping on validation C-index
    baseline   linear Cox model on the standardised tumour-pooled TAP-CT features, trained
               full-batch with AdamW and early stopping on validation C-index
    radiomics  elastic-net Cox model (scikit-survival CoxnetSurvivalAnalysis) on PyRadiomics
               features, with fewer selected features than 10% of the training cases; the
               penalty strength is chosen on the validation split

Each runner scores a configuration on the validation split (fit on 'fit', score on 'val'),
refits it on the whole training split, and predicts a risk score for any set of cases.
"""
from __future__ import annotations

import gc
import os

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torchsurv.loss.cox import neg_partial_log_likelihood

from .data import graph_loader, pooled_features
from .metrics import cindex, survival_metrics
from .model import build_model
from .tabular import feature_budget, fit_preprocessor, transform


def prediction_frame(case_ids, risk, table=None):
    frame = pd.DataFrame({'case_id': list(case_ids)})
    if table is not None and 'time' in table.columns:
        frame['time'] = table.loc[list(case_ids), 'time'].to_numpy(dtype=float)
        frame['event'] = table.loc[list(case_ids), 'event'].to_numpy(dtype=int)
    frame['risk'] = np.asarray(risk, dtype=float)
    return frame


def score_frame(frame, n_boot=1000, seed=0):
    return survival_metrics(frame['time'], frame['event'], frame['risk'], n_boot, seed)


def _val_cindex(table, ids, risk):
    event = table.loc[ids, 'event'].to_numpy()
    if event.sum() < 2:
        return float('nan')
    return cindex(table.loc[ids, 'time'].to_numpy(), event, risk)


# ── SP ────────────────────────────────────────────────────────────────────────

class SPRunner:
    name = 'sp'
    metric = 'cindex'
    model_file = 'model.pt'

    def __init__(self, ctx):
        self.ctx = ctx
        self.in_dim = ctx.in_dim

    def _loader(self, ids, params, shuffle):
        c = self.ctx
        return graph_loader(ids, c.table, c.graph_dir, 'survival', int(params['batch_size']), shuffle,
                            max_nodes=int(params.get('max_nodes', c.max_nodes)),
                            cache=c.cache_graphs)

    def _new_model(self, params, seed):
        torch.manual_seed(seed)
        return build_model('survival', self.in_dim, params).to(self.ctx.device)

    def _epoch(self, model, loader, optimizer):
        model.train()
        for batch in loader:
            batch = batch.to(self.ctx.device)
            event = batch.event.bool()
            if int(batch.num_graphs) < 2 or event.sum() < 1:
                continue                     # the Cox partial likelihood needs a pair with an event
            optimizer.zero_grad(set_to_none=True)
            log_risk = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = neg_partial_log_likelihood(log_risk, event, batch.time, reduction='mean')
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    @torch.no_grad()
    def _risk(self, model, loader):
        model.eval()
        out, ids = [], []
        for batch in loader:
            batch = batch.to(self.ctx.device)
            out.append(model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).cpu().numpy())
            ids.extend(list(batch.case_id))
        return np.concatenate(out), ids

    def objective(self, trial, params):
        c = self.ctx
        fit, val = c.groups['fit'], c.groups['val']
        try:
            model = self._new_model(params, c.seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'],
                                          weight_decay=params['weight_decay'])
            fit_loader = self._loader(fit, params, True)
            val_loader = self._loader(val, params, False)
            best, best_epoch, waited = -np.inf, 0, 0
            for epoch in range(1, c.max_epochs + 1):
                self._epoch(model, fit_loader, optimizer)
                risk, ids = self._risk(model, val_loader)
                score = _val_cindex(c.table, ids, risk)
                if epoch < c.min_epochs:
                    continue
                if score > best:
                    best, best_epoch, waited = score, epoch, 0
                else:
                    waited += 1
                    if waited >= c.patience:
                        break
            if best_epoch == 0:
                raise optuna.TrialPruned('no finite validation C-index')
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
        c = self.ctx
        epochs = int(attrs.get('best_epoch', c.max_epochs))
        model = self._new_model(params, seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'],
                                      weight_decay=params['weight_decay'])
        loader = self._loader(c.groups['train'], params, True)
        for _ in range(max(1, epochs)):
            self._epoch(model, loader, optimizer)
        return {'model': model, 'params': params, 'epochs': epochs}

    def predict(self, bundle, ids, table=None):
        risk, kept = self._risk(bundle['model'], self._loader(ids, bundle['params'], False))
        return prediction_frame(kept, risk, table)

    def save(self, bundle, out_dir):
        torch.save({'state_dict': bundle['model'].state_dict(), 'task': 'survival', 'model': 'sp',
                    'in_dim': self.in_dim, 'params': bundle['params'], 'epochs': bundle['epochs']},
                   os.path.join(out_dir, self.model_file))


# ── Baseline: linear Cox model on pooled TAP-CT features ─────────────────────

class BaselineRunner:
    name = 'baseline'
    metric = 'cindex'
    model_file = 'model.joblib'

    def __init__(self, ctx):
        self.ctx = ctx
        self.frame = ctx.pooled_frame()

    def _train(self, params, ids, epochs, seed, val=None):
        """Full-batch Cox regression; with val, early stopping on validation C-index."""
        c = self.ctx
        device = c.device
        scaler = StandardScaler().fit(self.frame.loc[ids].to_numpy())
        x = torch.tensor(scaler.transform(self.frame.loc[ids].to_numpy()), dtype=torch.float32,
                         device=device)
        time = torch.tensor(c.table.loc[ids, 'time'].to_numpy(), dtype=torch.float32, device=device)
        event = torch.tensor(c.table.loc[ids, 'event'].to_numpy().astype(bool), device=device)
        if val is not None:
            xv = torch.tensor(scaler.transform(self.frame.loc[val].to_numpy()), dtype=torch.float32,
                              device=device)
        torch.manual_seed(seed)
        model = torch.nn.Linear(x.shape[1], 1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'],
                                      weight_decay=params['weight_decay'])
        best, best_epoch, best_state, waited = -np.inf, epochs, None, 0
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            loss = neg_partial_log_likelihood(model(x).squeeze(-1), event, time, reduction='mean')
            if torch.isfinite(loss):
                loss.backward()
                optimizer.step()
            if val is None:
                continue
            model.eval()
            with torch.no_grad():
                score = _val_cindex(c.table, val, model(xv).squeeze(-1).cpu().numpy())
            if score > best:
                best, best_epoch, waited = score, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
                if waited >= c.patience_linear:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        weight = model.weight.detach().cpu().numpy().ravel()
        bias = float(model.bias.detach().cpu().numpy()[0])
        return {'scaler': scaler, 'weight': weight, 'bias': bias, 'params': params,
                'epochs': best_epoch}, best

    def objective(self, trial, params):
        c = self.ctx
        bundle, best = self._train(params, c.groups['fit'], c.max_epochs_linear, c.seed,
                                   val=c.groups['val'])
        if trial is not None:
            trial.set_user_attr('best_epoch', int(bundle['epochs']))
        return float(best) if best > -np.inf else float('nan')

    def refit(self, params, attrs, seed):
        epochs = int(attrs.get('best_epoch', self.ctx.max_epochs_linear))
        bundle, _ = self._train(params, self.ctx.groups['train'], epochs, seed)
        return bundle

    @staticmethod
    def risk(bundle, frame):
        return bundle['scaler'].transform(frame.to_numpy()) @ bundle['weight'] + bundle['bias']

    def predict(self, bundle, ids, table=None):
        ids = [c for c in ids if c in self.frame.index]
        return prediction_frame(ids, self.risk(bundle, self.frame.loc[ids]), table)

    def save(self, bundle, out_dir):
        joblib.dump({**bundle, 'task': 'survival', 'model': 'baseline'},
                    os.path.join(out_dir, self.model_file))


# ── Radiomics: elastic-net Cox model ─────────────────────────────────────────

class RadiomicsRunner:
    name = 'radiomics'
    metric = 'cindex'
    model_file = 'model.joblib'

    def __init__(self, ctx):
        self.ctx = ctx
        self.frame = ctx.features

    def _fit(self, params, ids):
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from sksurv.util import Surv
        t = self.ctx.table
        target = (t.loc[ids, 'time'].to_numpy(), t.loc[ids, 'event'].to_numpy())
        prep = fit_preprocessor(self.frame.loc[ids], params['corr_threshold'],
                                max_features=feature_budget(len(ids)), target=target,
                                corr_method='greedy')
        y = Surv.from_arrays(event=target[1].astype(bool), time=target[0])
        estimator = CoxnetSurvivalAnalysis(l1_ratio=params['l1_ratio'], alpha_min_ratio=0.05,
                                           n_alphas=int(params['n_alphas']), max_iter=100000)
        estimator.fit(transform(self.frame.loc[ids], prep), y)
        return estimator, prep

    def objective(self, trial, params):
        c = self.ctx
        estimator, prep = self._fit(params, c.groups['fit'])
        val = c.groups['val']
        x_val = transform(self.frame.loc[val], prep)
        best, best_alpha = -np.inf, float(estimator.alphas_[len(estimator.alphas_) // 2])
        for alpha in estimator.alphas_[::2]:
            try:
                score = _val_cindex(c.table, val, estimator.predict(x_val, alpha=alpha))
            except Exception:
                continue
            if score > best:
                best, best_alpha = score, float(alpha)
        if trial is not None:
            trial.set_user_attr('alpha', best_alpha)
            trial.set_user_attr('n_features', len(prep['keep']))
        return float(best) if best > -np.inf else float('nan')

    def refit(self, params, attrs, seed):
        estimator, prep = self._fit(params, self.ctx.groups['train'])
        alpha = float(attrs.get('alpha', estimator.alphas_[len(estimator.alphas_) // 2]))
        return {'estimator': estimator, 'prep': prep, 'alpha': alpha, 'params': params}

    def predict(self, bundle, ids, table=None):
        ids = [c for c in ids if c in self.frame.index]
        risk = bundle['estimator'].predict(transform(self.frame.loc[ids], bundle['prep']),
                                           alpha=bundle['alpha'])
        return prediction_frame(ids, risk, table)

    def save(self, bundle, out_dir):
        joblib.dump({**bundle, 'task': 'survival', 'model': 'radiomics'},
                    os.path.join(out_dir, self.model_file))


def make_runner(ctx, name):
    return {'sp': SPRunner, 'baseline': BaselineRunner, 'radiomics': RadiomicsRunner}[name](ctx)


# ── Applying a saved model to new cases ──────────────────────────────────────

def predict_saved(model_dir, case_ids, graph_dir=None, features=None, device='cpu', max_nodes=None):
    if os.path.exists(os.path.join(model_dir, 'model.pt')):
        ckpt = torch.load(os.path.join(model_dir, 'model.pt'), map_location=device, weights_only=False)
        params = dict(ckpt['params'])
        if max_nodes:
            params['max_nodes'] = max_nodes
        model = build_model('survival', ckpt['in_dim'], params)
        model.load_state_dict(ckpt['state_dict'])
        model.to(device).eval()
        loader = graph_loader(case_ids, None, graph_dir, 'survival', int(params['batch_size']), False,
                              max_nodes=int(params.get('max_nodes', 15000)))
        risk, ids = [], []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                risk.append(model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).cpu().numpy())
                ids.extend(list(batch.case_id))
        return prediction_frame(ids, np.concatenate(risk))
    bundle = joblib.load(os.path.join(model_dir, 'model.joblib'))
    if bundle['model'] == 'baseline':
        matrix, ids = pooled_features(graph_dir, case_ids)
        frame = pd.DataFrame(matrix, index=ids, columns=[f'tap_{k}' for k in range(matrix.shape[1])])
        return prediction_frame(ids, BaselineRunner.risk(bundle, frame))
    ids = [c for c in case_ids if c in features.index]
    risk = bundle['estimator'].predict(transform(features.loc[ids], bundle['prep']), alpha=bundle['alpha'])
    return prediction_frame(ids, risk)
