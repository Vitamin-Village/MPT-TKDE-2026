"""
DIFER baseline runner for MPT paper (48 datasets).
Clones DIFER from PasaLab/DIFER (already done), installs deps, then:
  1. Converts each dataset to DIFER's CSV+JSON format in a temp data dir
  2. Runs DIFER's iterative feature engineering pipeline
  3. Evaluates engineered features with LR/DT/RF/XGB downstream models
  4. Saves results to difer_results.csv

Usage:
    python run_difer.py

Notes:
  - DIFER DOES support regression (SklearnEnv lines 241-252 use RandomForestRegressor etc.)
  - Paper claim "no regression support" is factually incorrect
  - Large datasets (N>15000) are subsampled to 15000 rows
  - 5 seeds: {42, 123, 456, 789, 2024}, 70/30 split
"""

import os, sys, gc, time, json, shutil, warnings, tempfile, traceback
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

warnings.filterwarnings('ignore')

# Paths
BASE        = os.path.dirname(os.path.abspath(__file__))
DIFER_ROOT  = os.path.join(BASE, "DIFER")
RESULTS_DIR = os.path.join(BASE, "baseline_results")
RESULT_CSV  = os.path.join(BASE, "difer_results.csv")
OPENML_DIR  = os.path.join(BASE, "new_dataset", "openml")
NEWDS_DIR   = os.path.join(BASE, "new_dataset")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Add DIFER to path
sys.path.insert(0, DIFER_ROOT)
sys.path.insert(0, BASE)

SEEDS = [42, 123, 456, 789, 2024]
MAX_ROWS = 15000

# ─── XGBoost ─────────────────────────────────────────────────────────────────
try:
    import xgboost as xgb; HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ─── Dataset loading (reuse run_baselines_28 loader) ─────────────────────────
def load_all_datasets():
    from run_baselines_28 import load_all_datasets as _load
    return _load()

# ─── Preprocessing: simple numeric-only (DIFER expects numeric) ──────────────
def simple_preprocess(features_df, target_series, task_type):
    """Convert to pure-numeric numpy arrays, no scaling (DIFER does its own)."""
    fc = features_df.copy()
    # Encode any categorical columns
    for col in fc.columns:
        if fc[col].dtype == object or str(fc[col].dtype) == 'category':
            fc[col] = LabelEncoder().fit_transform(fc[col].astype(str))
    fc = fc.fillna(fc.median(numeric_only=True))
    X = fc.values.astype(np.float64)

    if task_type == 'classification':
        y = LabelEncoder().fit_transform(target_series.astype(str))
    else:
        y = target_series.values.astype(np.float64)
    return X, y

# ─── Downstream evaluation ───────────────────────────────────────────────────
def get_models(task_type, seed):
    models = {}
    if task_type == 'classification':
        models['LR']  = LogisticRegression(max_iter=1000, random_state=seed)
        models['DT']  = DecisionTreeClassifier(random_state=seed)
        models['RF']  = RandomForestClassifier(n_estimators=100, random_state=seed)
        if HAS_XGB:
            models['XGB'] = xgb.XGBClassifier(
                random_state=seed, use_label_encoder=False,
                eval_metric='logloss', verbosity=0)
    else:
        models['LR']  = LinearRegression()
        models['DT']  = DecisionTreeRegressor(random_state=seed)
        models['RF']  = RandomForestRegressor(n_estimators=100, random_state=seed)
        if HAS_XGB:
            models['XGB'] = xgb.XGBRegressor(random_state=seed, verbosity=0)
    return models

def eval_downstream(X_tr, y_tr, X_te, y_te, task_type, seed):
    results = {}
    for mn, model in get_models(task_type, seed).items():
        try:
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            if task_type == 'classification':
                score = accuracy_score(y_te, pred) * 100
            else:
                score = r2_score(y_te, pred)
            results[mn] = score
        except Exception as e:
            results[mn] = float('nan')
    return results

# ─── Write dataset in DIFER format to temp dir ───────────────────────────────
def write_difer_dataset(name, X, y, task_type, data_dir):
    """Write CSV (no header, last col = target) + JSON meta to data_dir."""
    n_feat = X.shape[1]
    df = pd.DataFrame(X, columns=[str(i) for i in range(n_feat)])
    df['target'] = y
    csv_path = os.path.join(data_dir, f"{name}.csv")
    df.to_csv(csv_path, index=False, header=False)

    meta = {str(i): 'num' for i in range(n_feat)}
    meta['task'] = 'R' if task_type == 'regression' else 'C'
    meta['time_budget'] = 600  # 10 min per dataset max
    json_path = os.path.join(data_dir, f"{name}.json")
    with open(json_path, 'w') as f:
        json.dump(meta, f)
    return csv_path, json_path

# ─── Run DIFER pipeline for one dataset ──────────────────────────────────────
def run_difer_on_dataset(name, X_all, y_all, task_type, temp_base):
    """
    Run DIFER's iterative feature engineering pipeline.
    Returns dict: seed -> {model_name -> score} for DIFER-augmented features.
    """
    import torch
    from autolearn.feat_selection.nfo.iter_train import set_cuda, set_random_seed, get_config
    from autolearn.feat_selection.nfo.feat_tree import generate_tree_from_str, FeatureGenerator
    from autolearn.feat_selection.nfo.tokenizer import Tokenizer
    from autolearn.feat_selection.nfo.controller import NFOController, Mode
    from autolearn.feat_selection.env import SklearnEnv
    from autolearn.feat_selection.dataset import MixDataset
    from autolearn.utils import Config, multi_train, set_time_budget, get_time_budget

    set_cuda("0")  # will fall back to cpu if no GPU
    device = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')

    file_path = os.path.join(DIFER_ROOT, 'autolearn', 'feat_selection', 'nfo')
    global_config = Config(os.path.join(file_path, 'config', 'default.json'))
    # Reduce iterations for speed (balance quality vs runtime)
    global_config.num_epoch = 50
    global_config.random_set_size = 64
    global_config.patience = 10

    # Create isolated data dir for this dataset
    data_dir = os.path.join(temp_base, name)
    os.makedirs(data_dir, exist_ok=True)

    # Temporarily patch DIFER's Dataset to use our data_dir
    import autolearn.data.dataset as _ds_module
    original_init = _ds_module.Dataset.__init__

    def patched_init(self, dname):
        self.dataset_name = dname
        path = Path(data_dir)
        self.data = pd.read_csv(path / f"{dname}.csv", header=None)
        with open(path / f"{dname}.json", 'r') as f:
            self.meta = json.load(f)
        self._x = None
        self._y = None
        from sklearn.preprocessing import LabelEncoder as _LE
        self._label_encoder = _LE()

    _ds_module.Dataset.__init__ = patched_init

    seed_results = {}

    try:
        for seed in SEEDS:
            set_random_seed(seed)
            np.random.seed(seed)

            # 70/30 split
            stratify = y_all if task_type == 'classification' else None
            try:
                X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(
                    X_all, y_all, test_size=0.3, random_state=seed, stratify=stratify)
            except ValueError:
                X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(
                    X_all, y_all, test_size=0.3, random_state=seed)

            # Write TRAIN split as DIFER dataset (DIFER does internal CV)
            write_difer_dataset(name, X_tr_raw, y_tr_raw, task_type, data_dir)

            scoring = 'f1_micro' if task_type == 'classification' else 'r2'
            env = SklearnEnv(
                name,
                global_config.max_order,
                model='RF',
                cv=3,
                parallel=False,
                n_estimators=10,
                scoring=scoring
            )
            set_time_budget(180)  # 3 min per seed

            tokenizer = Tokenizer(env.vocabulary, env.max_length)
            nfo = NFOController(
                tokenizer.vocab_size,
                tokenizer.max_length,
                tokenizer.padding_idx,
                tokenizer.start_idx
            )
            nfo.to(device)

            # Generate initial features + scores
            ckp_dir = os.path.join(temp_base, 'ckps', name, str(seed))
            os.makedirs(ckp_dir, exist_ok=True)
            feat_pool_dir = os.path.join(temp_base, 'pools', name, str(seed))
            os.makedirs(feat_pool_dir, exist_ok=True)

            feature_generator = FeatureGenerator(
                env,
                cur_iter=0,
                feature_pool=feat_pool_dir,
                population_size=global_config.random_set_size,
                ckp_path=ckp_dir,
                use_iter=None
            )
            features, scores = feature_generator.dataset
            seqs = tokenizer.transform(features)

            from sklearn.model_selection import train_test_split as tts
            x_train, x_valid, y_train, y_valid = tts(seqs, scores, test_size=0.2, shuffle=True)
            train_set = MixDataset(x_train, y_train)
            valid_set = MixDataset(x_valid, y_valid)

            # Train NFO
            nfo.set_mode(Mode.EPD)
            nfo.train()
            optimizer = torch.optim.Adam(
                nfo.parameters(), lr=global_config.lr,
                weight_decay=global_config.weight_decay
            )
            multi_train(
                train_set, nfo, optimizer,
                torch.nn.functional.mse_loss, torch.nn.functional.nll_loss,
                device,
                trade_off=global_config.trade_off,
                trade_off_epoch=global_config.trade_off_epoch,
                ckp_path=ckp_dir,
                patience=global_config.patience,
                valid_set=valid_set,
                epochs=global_config.num_epoch,
                batch_size=global_config.batch_size,
                time_budget=get_time_budget(),
                cur_iter=0
            )

            # Infer new features
            nfo.set_mode(Mode.INFER)
            nfo.eval()
            top_feat_count = min(48, len(feature_generator.features))
            original_top_feats = feature_generator.get_topk(top_feat_count)
            seqs_infer = tokenizer.transform(original_top_feats)

            new_feat_target = 16
            for opt_eta in np.arange(
                global_config.feat_opt_eta,
                global_config.feat_opt_eta * 10,
                global_config.feat_opt_eta * global_config.feat_opt_eta_inc
            ):
                _, new_seqs = nfo(
                    torch.tensor(seqs_infer, dtype=torch.long, device=device),
                    opt_eta=opt_eta,
                    score_threshold=global_config.score_threshold
                )
                new_feats = tokenizer.inverse_transform(new_seqs)
                feature_generator.append_new(new_feats)
                if feature_generator.new_feat > new_feat_target:
                    break

            feature_generator.pad_new_feats(new_feat_target)
            feature_generator.append(feature_generator.new_feats)

            # Get top features and construct them on TRAIN data
            best_feats = feature_generator.get_topk(
                min(new_feat_target, len(feature_generator.features)),
                duplicated=True
            )
            feat_trees = generate_tree_from_str(best_feats, env)

            # Build augmented feature matrices for train and test
            def build_augmented(X_raw, feat_trees, env_obj, y_raw):
                """Re-point env to X_raw, build augmented feature matrix."""
                # Temporarily swap env dataset instances
                orig_instances = env_obj.dataset._x
                orig_labels    = env_obj.dataset._y
                orig_data      = env_obj.dataset.data

                n_feat = X_raw.shape[1]
                # Use integer column names so env.get_feat(int_idx) works correctly
                df_feat = pd.DataFrame(X_raw, columns=list(range(n_feat)))
                df_tgt  = pd.Series(y_raw, name='target')
                env_obj.dataset.data = pd.concat([df_feat, df_tgt], axis=1)
                env_obj.dataset._x = df_feat
                env_obj.dataset._y = df_tgt

                extra_cols = []
                for ft in feat_trees:
                    try:
                        col = env_obj.construct_feature(ft)
                        extra_cols.append(col)
                    except Exception:
                        pass

                # Restore
                env_obj.dataset.data = orig_data
                env_obj.dataset._x = orig_instances
                env_obj.dataset._y = orig_labels

                if extra_cols:
                    extra = np.column_stack(extra_cols)
                    extra = np.where(np.isfinite(extra), extra, 0.0)
                    return np.hstack([X_raw, extra])
                return X_raw

            X_tr_aug = build_augmented(X_tr_raw, feat_trees, env, y_tr_raw)
            X_te_aug = build_augmented(X_te_raw, feat_trees, env, y_te_raw)

            # Replace inf/nan
            X_tr_aug = np.where(np.isfinite(X_tr_aug), X_tr_aug, 0.0)
            X_te_aug = np.where(np.isfinite(X_te_aug), X_te_aug, 0.0)

            # Per-column robust clipping: cap each generated col at 5x its training 99.5th-percentile abs.
            # DIFER feature trees (x*y*z...) can produce values up to 1e16 which break linear models.
            # This sanitization is applied uniformly to all downstream models for fair comparison.
            tr_abs = np.abs(X_tr_aug)
            col_cap = np.percentile(tr_abs, 99.5, axis=0) * 5.0
            col_cap = np.where(col_cap > 0, col_cap, 1.0)
            X_tr_aug = np.clip(X_tr_aug, -col_cap, col_cap)
            X_te_aug = np.clip(X_te_aug, -col_cap, col_cap)

            # Save augmented features for tuned model evaluation
            aug_dir = os.path.join(BASE, 'difer_augmented_features')
            os.makedirs(aug_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(aug_dir, f'{name}_{seed}.npz'),
                X_tr=X_tr_aug, X_te=X_te_aug,
                y_tr=y_tr_raw, y_te=y_te_raw,
                task_type=np.array([task_type]),
            )

            scores_dict = eval_downstream(X_tr_aug, y_tr_raw, X_te_aug, y_te_raw, task_type, seed)
            seed_results[seed] = scores_dict

            # Cleanup GPU memory
            del nfo, optimizer
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            gc.collect()

    finally:
        _ds_module.Dataset.__init__ = original_init

    return seed_results


# ─── Main loop ───────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("DIFER Baseline Runner")
    print("=" * 70)

    # Load all 48 datasets
    print("\nLoading datasets...")
    all_datasets = load_all_datasets()
    print(f"Loaded {len(all_datasets)} datasets")

    # Dataset order: small first, large last
    dataset_names = list(all_datasets.keys())

    records = []
    temp_base = os.path.join(BASE, '_difer_tmp')
    os.makedirs(temp_base, exist_ok=True)

    for ds_name in dataset_names:
        ds = all_datasets[ds_name]
        features_df = ds['features']
        target_s    = ds['target']
        task_type   = ds['task_type']

        print(f"\n{'─'*60}")
        print(f"Dataset: {ds_name} | task={task_type} | N={len(target_s)} | D={features_df.shape[1]}")

        # Subsample large datasets
        if len(target_s) > MAX_ROWS:
            idx = np.random.RandomState(42).choice(len(target_s), MAX_ROWS, replace=False)
            features_df = features_df.iloc[idx].reset_index(drop=True)
            target_s    = target_s.iloc[idx].reset_index(drop=True)
            print(f"  [subsample] reduced to {MAX_ROWS} rows")

        # Simple preprocessing (DIFER needs numeric)
        try:
            X_all, y_all = simple_preprocess(features_df, target_s, task_type)
        except Exception as e:
            print(f"  [FAIL] preprocess: {e}")
            records.append({'dataset': ds_name, 'task_type': task_type,
                            'method': 'DIFER', 'seed': None,
                            'model': None, 'score': None, 'error': str(e)})
            continue

        print(f"  Shape after preprocessing: {X_all.shape}")

        # Run DIFER
        t0 = time.time()
        try:
            seed_results = run_difer_on_dataset(ds_name, X_all, y_all, task_type, temp_base)
            elapsed = time.time() - t0

            for seed, model_scores in seed_results.items():
                for model_name, score in model_scores.items():
                    records.append({
                        'dataset':   ds_name,
                        'task_type': task_type,
                        'method':    'DIFER',
                        'seed':      seed,
                        'model':     model_name,
                        'score':     score,
                        'error':     None
                    })
                    metric = "Acc%" if task_type == 'classification' else "R2"
                    print(f"  seed={seed} {model_name}: {metric}={score:.4f}")

            print(f"  Completed in {elapsed:.1f}s")

        except Exception as e:
            elapsed = time.time() - t0
            tb = traceback.format_exc()
            print(f"  [FAIL] {ds_name}: {e}")
            print(f"  Traceback:\n{tb}")
            records.append({'dataset': ds_name, 'task_type': task_type,
                            'method': 'DIFER', 'seed': None,
                            'model': None, 'score': None, 'error': str(e)})

        # Save incrementally after each dataset
        df_out = pd.DataFrame(records)
        df_out.to_csv(RESULT_CSV, index=False)
        print(f"  Saved {len(records)} rows to {RESULT_CSV}")

        gc.collect()

    # Final save and summary
    df_out = pd.DataFrame(records)
    df_out.to_csv(RESULT_CSV, index=False)

    print("\n" + "=" * 70)
    print("DIFER RESULTS SUMMARY")
    print("=" * 70)

    success = df_out[df_out['error'].isna() & df_out['score'].notna()]
    failed  = df_out[df_out['error'].notna() | df_out['score'].isna()]

    if len(success) > 0:
        summary = (success.groupby(['dataset', 'task_type', 'model'])['score']
                   .mean().reset_index())
        print(summary.to_string(index=False))

    if len(failed) > 0:
        fail_ds = failed['dataset'].unique()
        print(f"\nFailed datasets ({len(fail_ds)}): {list(fail_ds)}")
        for _, row in failed.drop_duplicates('dataset').iterrows():
            print(f"  {row['dataset']}: {row['error']}")

    print(f"\nResults saved to: {RESULT_CSV}")
    print(f"Total records: {len(df_out)}")

    # Cleanup temp dir
    try:
        shutil.rmtree(temp_base)
    except Exception:
        pass


if __name__ == '__main__':
    main()
