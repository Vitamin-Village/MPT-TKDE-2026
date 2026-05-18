"""
MPT with all tuned downstream models -- 48 datasets x 5 seeds.

Feature sets: Original, Generated, Combined
Downstream models (all tuned):
  LR (default), RidgeCV, LassoCV,
  DT_tuned (Optuna 15), RF_tuned (Optuna 15), XGB_tuned (Optuna 15),
  LGB_tuned (Optuna 15), CB_tuned (Optuna 15)

Output: mpt_tuned_results.csv
  Columns: Dataset, Seed, Feature_Set, Model, Metric (R2 or Accuracy)
"""

import os, sys, gc, time, warnings, traceback
# Force UTF-8 stdout/stderr on Windows to avoid cp949 encode errors
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, 'paper_mpt'))

# Imports from the canonical paper MPT runner.
from run_all import (MPT, MultiPerspectiveLoss,
                     SimpleDataset, preprocess)

# ── imports from run_baselines_28.py ─────────────────────────────────────────
from run_baselines_28 import load_all_datasets

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, r2_score
from sklearn.linear_model import (LinearRegression, LogisticRegression,
                                   RidgeCV, LassoCV)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import xgboost as xgb
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except ImportError:
    CatBoostClassifier = CatBoostRegressor = None
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# ─────────────────────────────────────────────────────────────────────────────
SEEDS = [42, 123, 456, 789, 2024]
EPOCHS = 150
OPTUNA_TRIALS = 10
MAX_N = 15000
OUT_CSV = os.path.join(BASE, 'mpt_tuned_results.csv')


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mem_check():
    if HAS_PSUTIL:
        vm = psutil.virtual_memory()
        print(f"  RAM: {vm.used/1e9:.1f}/{vm.total/1e9:.1f} GB  ({vm.percent:.1f}%)",
              flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tuned model helpers  (pattern from run_all_finetuned.py)
# ─────────────────────────────────────────────────────────────────────────────

def _default_model(model_type, task_type, seed):
    if model_type == 'XGB':
        kw = dict(random_state=seed, verbosity=0)
        if task_type == 'classification':
            kw.update(use_label_encoder=False, eval_metric='logloss')
            return xgb.XGBClassifier(**kw)
        return xgb.XGBRegressor(**kw)
    elif model_type == 'RF':
        return (RandomForestClassifier(random_state=seed)
                if task_type == 'classification'
                else RandomForestRegressor(random_state=seed))
    elif model_type == 'DT':
        return (DecisionTreeClassifier(random_state=seed)
                if task_type == 'classification'
                else DecisionTreeRegressor(random_state=seed))
    elif model_type == 'LGB':
        if lgb is None:
            raise ImportError("lightgbm is not installed")
        kw = dict(random_state=seed, verbosity=-1, n_jobs=1)
        return (lgb.LGBMClassifier(**kw) if task_type == 'classification'
                else lgb.LGBMRegressor(**kw))
    elif model_type == 'CB':
        if CatBoostClassifier is None or CatBoostRegressor is None:
            raise ImportError("catboost is not installed")
        kw = dict(random_seed=seed, verbose=0, iterations=500)
        return (CatBoostClassifier(**kw) if task_type == 'classification'
                else CatBoostRegressor(**kw))


def tune_model_optuna(X_tr, y_tr, model_type, task_type, seed):
    if len(X_tr) < 30:
        return _default_model(model_type, task_type, seed)

    val_size = min(0.2, max(20, int(len(X_tr) * 0.2)) / len(X_tr))
    stratify = y_tr if task_type == 'classification' else None
    try:
        Xt, Xv, yt, yv = train_test_split(X_tr, y_tr, test_size=val_size,
                                            random_state=seed, stratify=stratify)
    except Exception:
        Xt, Xv, yt, yv = train_test_split(X_tr, y_tr, test_size=val_size,
                                            random_state=seed)

    def objective(trial):
        if model_type == 'XGB':
            p = {
                'n_estimators':      trial.suggest_int('n_estimators', 50, 500),
                'max_depth':         trial.suggest_int('max_depth', 3, 10),
                'learning_rate':     trial.suggest_float('lr', 0.01, 0.3, log=True),
                'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree':  trial.suggest_float('colsample', 0.6, 1.0),
                'min_child_weight':  trial.suggest_int('mcw', 1, 10),
                'reg_alpha':         trial.suggest_float('alpha', 1e-8, 10, log=True),
                'reg_lambda':        trial.suggest_float('lam', 1e-8, 10, log=True),
                'random_state': seed, 'verbosity': 0,
            }
            if task_type == 'classification':
                p.update(use_label_encoder=False, eval_metric='logloss')
                m = xgb.XGBClassifier(**p)
            else:
                m = xgb.XGBRegressor(**p)
        elif model_type == 'RF':
            p = {
                'n_estimators':      trial.suggest_int('n_estimators', 50, 300),
                'max_depth':         trial.suggest_int('max_depth', 3, 20),
                'min_samples_split': trial.suggest_int('mss', 2, 20),
                'min_samples_leaf':  trial.suggest_int('msl', 1, 10),
                'random_state': seed,
            }
            m = (RandomForestClassifier(**p) if task_type == 'classification'
                 else RandomForestRegressor(**p))
        elif model_type == 'DT':
            p = {
                'max_depth':         trial.suggest_int('max_depth', 2, 20),
                'min_samples_split': trial.suggest_int('mss', 2, 20),
                'min_samples_leaf':  trial.suggest_int('msl', 1, 10),
                'random_state': seed,
            }
            m = (DecisionTreeClassifier(**p) if task_type == 'classification'
                 else DecisionTreeRegressor(**p))
        elif model_type == 'LGB':
            if lgb is None:
                raise ImportError("lightgbm is not installed")
            p = {
                'n_estimators':      trial.suggest_int('n_estimators', 50, 500),
                'max_depth':         trial.suggest_int('max_depth', 3, 12),
                'learning_rate':     trial.suggest_float('lr', 0.01, 0.3, log=True),
                'num_leaves':        trial.suggest_int('num_leaves', 15, 127),
                'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree':  trial.suggest_float('colsample', 0.6, 1.0),
                'reg_alpha':         trial.suggest_float('alpha', 1e-8, 10, log=True),
                'reg_lambda':        trial.suggest_float('lam', 1e-8, 10, log=True),
                'random_state': seed, 'verbosity': -1, 'n_jobs': 1,
            }
            m = (lgb.LGBMClassifier(**p) if task_type == 'classification'
                 else lgb.LGBMRegressor(**p))
        elif model_type == 'CB':
            if CatBoostClassifier is None or CatBoostRegressor is None:
                raise ImportError("catboost is not installed")
            p = {
                'iterations':        trial.suggest_int('iterations', 100, 800),
                'depth':             trial.suggest_int('depth', 3, 10),
                'learning_rate':     trial.suggest_float('lr', 0.01, 0.3, log=True),
                'l2_leaf_reg':       trial.suggest_float('l2', 1e-3, 10, log=True),
                'random_seed': seed, 'verbose': 0,
            }
            m = (CatBoostClassifier(**p) if task_type == 'classification'
                 else CatBoostRegressor(**p))
        else:
            return 0.0

        m.fit(Xt, yt)
        pred = m.predict(Xv)
        return (accuracy_score(yv, pred) if task_type == 'classification'
                else r2_score(yv, pred))

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)

    best = study.best_params
    if model_type == 'XGB':
        remap = {'lr': 'learning_rate', 'colsample': 'colsample_bytree',
                 'mcw': 'min_child_weight', 'alpha': 'reg_alpha', 'lam': 'reg_lambda'}
        best = {remap.get(k, k): v for k, v in best.items()}
        best['random_state'] = seed; best['verbosity'] = 0; best['n_jobs'] = 4
        if task_type == 'classification':
            best.update(use_label_encoder=False, eval_metric='logloss')
            return xgb.XGBClassifier(**best)
        return xgb.XGBRegressor(**best)
    elif model_type == 'RF':
        remap = {'mss': 'min_samples_split', 'msl': 'min_samples_leaf'}
        best = {remap.get(k, k): v for k, v in best.items()}
        best['random_state'] = seed; best['n_jobs'] = 4
        return (RandomForestClassifier(**best) if task_type == 'classification'
                else RandomForestRegressor(**best))
    elif model_type == 'DT':
        remap = {'mss': 'min_samples_split', 'msl': 'min_samples_leaf'}
        best = {remap.get(k, k): v for k, v in best.items()}
        best['random_state'] = seed
        return (DecisionTreeClassifier(**best) if task_type == 'classification'
                else DecisionTreeRegressor(**best))
    elif model_type == 'LGB':
        if lgb is None:
            raise ImportError("lightgbm is not installed")
        remap = {'lr': 'learning_rate', 'colsample': 'colsample_bytree',
                 'alpha': 'reg_alpha', 'lam': 'reg_lambda'}
        best = {remap.get(k, k): v for k, v in best.items()}
        best['random_state'] = seed; best['verbosity'] = -1; best['n_jobs'] = 4
        return (lgb.LGBMClassifier(**best) if task_type == 'classification'
                else lgb.LGBMRegressor(**best))
    elif model_type == 'CB':
        if CatBoostClassifier is None or CatBoostRegressor is None:
            raise ImportError("catboost is not installed")
        remap = {'lr': 'learning_rate', 'l2': 'l2_leaf_reg'}
        best = {remap.get(k, k): v for k, v in best.items()}
        best['random_seed'] = seed; best['verbose'] = 0; best['thread_count'] = 4
        return (CatBoostClassifier(**best) if task_type == 'classification'
                else CatBoostRegressor(**best))


def get_all_tuned_models(X_tr, y_tr, task_type, seed):
    """Build all 6 downstream models (tuned where applicable)."""
    models = {}

    # LR — no HP tuning
    models['LR'] = (LogisticRegression(max_iter=1000, random_state=seed)
                    if task_type == 'classification'
                    else LinearRegression())

    # RidgeCV
    if task_type == 'classification':
        best_c, best_s = 1.0, -np.inf
        for c in np.logspace(-3, 3, 8):
            try:
                lr = LogisticRegression(max_iter=1000, penalty='l2', C=c,
                                        random_state=seed)
                s = cross_val_score(lr, X_tr, y_tr,
                                    cv=min(3, len(np.unique(y_tr))),
                                    scoring='accuracy').mean()
                if s > best_s:
                    best_s = s; best_c = c
            except Exception:
                pass
        models['RidgeCV'] = LogisticRegression(max_iter=1000, penalty='l2',
                                                C=best_c, random_state=seed)
    else:
        models['RidgeCV'] = RidgeCV(alphas=np.logspace(-4, 4, 20))

    # LassoCV
    if task_type == 'classification':
        best_c, best_s = 1.0, -np.inf
        for c in np.logspace(-3, 3, 8):
            try:
                lr = LogisticRegression(max_iter=1000, penalty='l1',
                                        solver='saga', C=c, random_state=seed)
                s = cross_val_score(lr, X_tr, y_tr,
                                    cv=min(3, len(np.unique(y_tr))),
                                    scoring='accuracy').mean()
                if s > best_s:
                    best_s = s; best_c = c
            except Exception:
                pass
        models['LassoCV'] = LogisticRegression(max_iter=1000, penalty='l1',
                                                solver='saga', C=best_c,
                                                random_state=seed)
    else:
        models['LassoCV'] = LassoCV(alphas=np.logspace(-4, 1, 20),
                                     max_iter=5000, random_state=seed)

    # DT / RF / XGB / LGB / CB — Optuna
    model_specs = [('DT_tuned', 'DT'), ('RF_tuned', 'RF'), ('XGB_tuned', 'XGB')]
    if lgb is not None:
        model_specs.append(('LGB_tuned', 'LGB'))
    if CatBoostClassifier is not None and CatBoostRegressor is not None:
        model_specs.append(('CB_tuned', 'CB'))
    for name, mtype in model_specs:
        try:
            models[name] = tune_model_optuna(X_tr, y_tr, mtype, task_type, seed)
        except Exception as e:
            log(f"    {name} tuning failed ({e}), using default")
            models[name] = _default_model(mtype, task_type, seed)

    return models


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helper
# ─────────────────────────────────────────────────────────────────────────────

MODEL_TIMEOUT_SEC = 14400  # per-model hard wall-clock cap (4h, raised from 3600s — isolet/har Combined CB_tuned hit 3600s wall and produced NaN)


def _fit_predict_with_timeout(mdl, X_tr, y_tr, X_te, timeout=MODEL_TIMEOUT_SEC):
    """Run mdl.fit + mdl.predict in a daemon thread; timeout returns (None, 'timeout')."""
    import threading
    holder = {'preds': None, 'err': None, 'done': False}
    def _worker():
        try:
            mdl.fit(X_tr, y_tr)
            holder['preds'] = mdl.predict(X_te)
            holder['done'] = True
        except Exception as e:
            holder['err'] = f'{type(e).__name__}: {e}'
            holder['done'] = True
    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if not holder['done']:
        return None, f'timeout_{timeout}s'
    if holder['err']:
        return None, holder['err']
    return holder['preds'], None


def eval_feature_set(X_tr, y_tr, X_te, y_te, task_type, seed, ts,
                     feature_set_name, dataset_name):
    """Evaluate one feature set with all tuned models. Returns list of dicts."""
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

    metric_name = "Accuracy" if task_type == 'classification' else "R2"
    models = get_all_tuned_models(X_tr, y_tr, task_type, seed)
    rows = []
    for mn, mdl in models.items():
        preds, err = _fit_predict_with_timeout(mdl, X_tr, y_tr, X_te)
        if err:
            log(f"    [WARN] {feature_set_name}/{mn} {err} → NaN")
            rows.append({
                'Dataset':     dataset_name,
                'Seed':        seed,
                'Feature_Set': feature_set_name,
                'Model':       mn,
                metric_name:   np.nan,
            })
            continue
        try:
            if task_type == 'regression' and ts is not None:
                yt = ts.inverse_transform(y_te.reshape(-1, 1)).flatten()
                pe = ts.inverse_transform(preds.reshape(-1, 1)).flatten()
            else:
                yt, pe = y_te, preds
            score = (accuracy_score(yt, pe) * 100
                     if task_type == 'classification'
                     else r2_score(yt, pe) * 100)
            rows.append({
                'Dataset':     dataset_name,
                'Seed':        seed,
                'Feature_Set': feature_set_name,
                'Model':       mn,
                metric_name:   score,
            })
        except Exception as e:
            log(f"    [WARN] {feature_set_name}/{mn} scoring err: {e}")
            rows.append({
                'Dataset':     dataset_name,
                'Seed':        seed,
                'Feature_Set': feature_set_name,
                'Model':       mn,
                metric_name:   np.nan,
            })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# MPT training + feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def train_mpt(X_tr, y_tr, n_features, n_classes, task_type, G, seed, device):
    """Train MPT for EPOCHS and return the fitted model."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = MPT(n_features, n_classes, task_type,
                max_groups=G, embed_dim=64).to(device)
    criterion = MultiPerspectiveLoss()
    optimizer = AdamW(list(model.parameters()) + list(criterion.parameters()),
                      lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    bs = 256 if len(y_tr) < 1000 else 512 if len(y_tr) < 10000 else 1024
    loader = DataLoader(SimpleDataset(X_tr, y_tr), batch_size=bs,
                        shuffle=True, pin_memory=(device.type == 'cuda'))

    for epoch in range(EPOCHS):
        model.train()
        for feats, tgts in loader:
            feats, tgts = feats.to(device), tgts.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                out = model(feats, training=True)
                loss, _ = criterion(out, tgts, task_type)
            if torch.isnan(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

    return model, bs


# ─────────────────────────────────────────────────────────────────────────────
# Per-dataset runner
# ─────────────────────────────────────────────────────────────────────────────

def run_dataset(name, data, device, already_done, save_fn=None):
    features, target, task_type = (data['features'], data['target'],
                                   data['task_type'])
    log(f"  Preprocessing {name} ...")
    X, y, ts = preprocess(features, target, task_type)

    # Subsample if needed
    if len(X) > MAX_N:
        rng = np.random.RandomState(0)
        idx = rng.choice(len(X), MAX_N, replace=False)
        X, y = X[idx], y[idx]
        log(f"  Subsampled to {MAX_N}")

    n_features = X.shape[1]
    n_classes = int(len(np.unique(y))) if task_type == 'classification' else 1
    G = min(4, max(n_features, 2))

    log(f"  {task_type} | N={len(y)} D={n_features} G={G}")

    all_rows = []
    REQUIRED_MODELS = {'LR','RidgeCV','LassoCV','DT_tuned','RF_tuned','XGB_tuned','LGB_tuned','CB_tuned'}
    REQUIRED_FS = {'Original','Generated','Combined'}
    for si, seed in enumerate(SEEDS):
        have = {(m, fs) for (d, s, m, fs) in already_done if d == name and s == seed}
        needed = {(m, fs) for m in REQUIRED_MODELS for fs in REQUIRED_FS}
        if needed.issubset(have):
            log(f"  [SKIP] seed {seed} fully complete (24/24 cells)")
            continue

        log(f"  Seed {si+1}/{len(SEEDS)} ({seed}) - training MPT ...")
        t0 = time.time()

        stratify = y if task_type == 'classification' else None
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.3, random_state=seed, stratify=stratify)
        except Exception:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.3, random_state=seed)

        try:
            model, bs = train_mpt(X_tr, y_tr, n_features, n_classes,
                                   task_type, G, seed, device)
        except Exception as e:
            log(f"  [ERROR] MPT training failed for {name} seed={seed}: {e}")
            traceback.print_exc()
            continue

        # Extract generated features
        nf_tr, _ = model.generate_features(X_tr, batch_size=256, device=device)
        nf_te, _ = model.generate_features(X_te, batch_size=256, device=device)

        # Drop zero-variance generated features
        var = np.var(nf_tr, axis=0)
        active = var > 1e-6
        nf_tr = nf_tr[:, active]
        nf_te = nf_te[:, active]

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        train_elapsed = time.time() - t0
        log(f"  MPT done in {train_elapsed:.1f}s | active generated dims={active.sum()}")

        # Build feature sets
        feature_sets = {
            'Original':  (X_tr,                           X_te),
            'Generated': (nf_tr,                          nf_te),
            'Combined':  (np.hstack([X_tr, nf_tr]),       np.hstack([X_te, nf_te])),
        }

        # Skip Generated / Combined if all features were dropped
        if active.sum() == 0:
            log(f"  [WARN] No active generated features — skipping Generated/Combined")
            feature_sets = {'Original': (X_tr, X_te)}

        # Evaluate each feature set
        seed_rows = []
        for fs_name, (xtr, xte) in feature_sets.items():
            log(f"    Evaluating {fs_name} ({xtr.shape[1]} dims) ...")
            rows = eval_feature_set(xtr, y_tr, xte, y_te, task_type, seed,
                                    ts, fs_name, name)
            seed_rows.extend(rows)
        all_rows.extend(seed_rows)

        # Per-seed incremental save (prevents loss on kill mid-dataset)
        if save_fn is not None and seed_rows:
            try:
                save_fn(seed_rows)
            except Exception as e:
                log(f"  [WARN] per-seed save failed: {e}")

        log(f"  Seed {seed} complete ({time.time()-t0:.1f}s total)")

    return all_rows


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _scan_union_already_done():
    """Scan all mpt_tuned_*.csv files (excluding backups) and return union of cells."""
    import glob
    cells = set()
    for csv in glob.glob(os.path.join(BASE, 'mpt_tuned_*.csv')):
        if 'backup' in os.path.basename(csv).lower():
            continue
        try:
            prev = pd.read_csv(csv)
            for _, row in prev.iterrows():
                cells.add((row['Dataset'], int(row['Seed']), str(row['Model']),
                           str(row.get('Feature_Set', ''))))
        except Exception:
            pass
    return cells


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log(f"MPT Tuned Experiment | device={device}")
    mem_check()

    # Resume support: union over all mpt_tuned_*.csv (catches sibling slots' progress)
    already_done = _scan_union_already_done()
    log(f"Resuming — {len(already_done)} (dataset, seed, model, fs) cells already done (union)")

    log("Loading datasets ...")
    datasets = load_all_datasets()
    log(f"Loaded {len(datasets)} datasets")

    ds_names = sorted(datasets.keys())
    log(f"Datasets: {ds_names}")

    all_results = []
    # Load existing rows to preserve them
    if os.path.exists(OUT_CSV):
        try:
            all_results = [pd.read_csv(OUT_CSV)]
        except Exception:
            pass

    # Closure: append new rows to all_results + dedup + save to CSV (per-seed call)
    def _save_seed(seed_rows):
        df_new = pd.DataFrame(seed_rows)
        all_results.append(df_new)
        combined = pd.concat(all_results, ignore_index=True)
        dedup_keys = [c for c in ['Dataset','Seed','Model','Feature_Set'] if c in combined.columns]
        if dedup_keys:
            combined = combined.drop_duplicates(subset=dedup_keys, keep='last')
        combined.to_csv(OUT_CSV, index=False)
        log(f"  [save] {len(combined)} rows")

    for di, name in enumerate(ds_names):
        log(f"\n{'='*60}")
        log(f"[{di+1}/{len(ds_names)}] Dataset: {name}")
        log(f"{'='*60}")
        mem_check()

        # Refresh already_done from union of all mpt_tuned_*.csv to catch sibling progress
        fresh = _scan_union_already_done()
        new_count = len(fresh - already_done)
        if new_count > 0:
            log(f"  [union refresh] +{new_count} cells from sibling slots (total {len(fresh)})")
        already_done = fresh

        # Skip dataset entirely if all 120 cells (5 seeds * 8 models * 3 fs) are present
        ds_cells = sum(1 for k in already_done if k[0] == name)
        if ds_cells >= 120:
            log(f"  [SKIP DATASET] {name}: {ds_cells}/120 cells already done in union")
            continue

        try:
            rows = run_dataset(name, datasets[name], device, already_done, save_fn=_save_seed)
        except Exception as e:
            log(f"[ERROR] {name}: {e}")
            traceback.print_exc()
            rows = []

        if rows:
            df_new = pd.DataFrame(rows)
            all_results.append(df_new)
            # Save incrementally after every dataset
            try:
                combined = pd.concat(all_results, ignore_index=True)
                dedup_keys = [c for c in ['Dataset','Seed','Model','Feature_Set'] if c in combined.columns]
                if dedup_keys:
                    combined = combined.drop_duplicates(subset=dedup_keys, keep='last')
                combined.to_csv(OUT_CSV, index=False)
                log(f"Saved {len(combined)} rows to {OUT_CSV}")
            except Exception as e:
                log(f"[WARN] Could not save CSV: {e}")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final save
    if all_results:
        final = pd.concat(all_results, ignore_index=True)
        final.to_csv(OUT_CSV, index=False)
        log(f"\nDone. Final CSV: {OUT_CSV}  ({len(final)} rows)")
        log(f"Datasets covered: {final['Dataset'].nunique()}")
    else:
        log("No results generated.")


if __name__ == '__main__':
    main()
