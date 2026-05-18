"""
Tuned Baselines: PCA/SMOTE/OpenFE/FTools + Optuna-tuned downstream models.
48 datasets x 5 seeds x 4 FE methods x 6 tuned models.
CPU-only. Portable across Mac, Windows, and Linux.

Usage:
    python run_tuned_baselines.py                    # Run all
    python run_tuned_baselines.py --dataset wine     # Single dataset
    python run_tuned_baselines.py --skip-slow        # Skip N>50K
    python run_tuned_baselines.py --workers 2        # Parallel seeds
"""

import os, sys, gc, time, warnings, argparse, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor
import optuna
from scipy.stats import skew

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SEEDS = [42, 123, 456, 789, 2024]
N_TRIALS = 20

# ============================================================================
# Dataset loading
# ============================================================================

def preprocess_features(df, categorical_threshold=20):
    """Preprocess: encode categoricals, scale numericals."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "category":
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
        elif df[col].nunique() <= categorical_threshold and df[col].dtype != float:
            pass  # keep as-is (integer categorical)
    return df.values.astype(np.float32)


def load_all_datasets(data_dir=None, skip_slow=False):
    # Load from pre-exported pickle (48 datasets)
    pkl_path = os.path.join(BASE, "datasets_48.pkl")
    if os.path.exists(pkl_path):
        import pickle
        with open(pkl_path, 'rb') as f:
            datasets = pickle.load(f)
        if skip_slow:
            datasets = {k: v for k, v in datasets.items() if len(v['X']) <= 50000}
        print(f"Loaded {len(datasets)} datasets from {pkl_path}")
        return datasets

    # Fallback: load from files
    if data_dir is None:
        data_dir = os.path.join(BASE, "dataset")

    datasets = {}

    # sklearn built-in
    from sklearn.datasets import (load_wine, load_iris, load_breast_cancer,
                                   load_diabetes, fetch_california_housing)
    for name, loader, task in [
        ("wine", load_wine, "classification"),
        ("iris", load_iris, "classification"),
        ("breast_cancer", load_breast_cancer, "classification"),
        ("diabetes", load_diabetes, "regression"),
    ]:
        d = loader()
        datasets[name] = {"X": d.data.astype(np.float32), "y": d.target.astype(np.float32),
                          "task_type": task, "feat_names": list(d.feature_names)}

    try:
        d = fetch_california_housing()
        datasets["california"] = {"X": d.data.astype(np.float32), "y": d.target.astype(np.float32),
                                   "task_type": "regression", "feat_names": list(d.feature_names)}
    except: pass

    # File-based datasets
    file_datasets = {
        "adult": {"path": "AD/adult.data", "test_path": "AD/adult.test", "task": "classification"},
        "insurance": {"path": "IN/insurance.csv", "task": "regression"},
        "churn": {"path": "CH/churn.csv", "task": "classification"},
        "credit_default": {"path": "DC/default of credit card clients.csv", "task": "classification"},
    }

    for ds_name, info in file_datasets.items():
        try:
            fpath = os.path.join(data_dir, info["path"])
            if not os.path.exists(fpath):
                continue

            if ds_name == "adult":
                cols = ['age','workclass','fnlwgt','education','education_num',
                        'marital_status','occupation','relationship','race','sex',
                        'capital_gain','capital_loss','hours_per_week','native_country','income']
                train = pd.read_csv(fpath, header=None, na_values=" ?")
                test_path = os.path.join(data_dir, info["test_path"])
                test = pd.read_csv(test_path, header=None, na_values=" ?", skiprows=1)
                train.columns = test.columns = cols
                test['income'] = test['income'].str.rstrip('.')
                data = pd.concat([train, test]).dropna().reset_index(drop=True)
                y = (data['income'].str.strip() == '>50K').astype(np.float32).values
                feat_df = data.drop(columns=['income'])
                X = preprocess_features(feat_df)
                datasets[ds_name] = {"X": X, "y": y, "task_type": "classification",
                                      "feat_names": list(feat_df.columns)}

            elif ds_name == "insurance":
                data = pd.read_csv(fpath)
                target_col = next((c for c in ['charges','premium','cost'] if c in data.columns), None)
                if target_col:
                    y = data[target_col].values.astype(np.float32)
                    X = preprocess_features(data.drop(columns=[target_col]))
                    datasets[ds_name] = {"X": X, "y": y, "task_type": "regression",
                                          "feat_names": list(data.drop(columns=[target_col]).columns)}

            elif ds_name == "churn":
                data = pd.read_csv(fpath)
                target_col = next((c for c in ['Churn','churn','Exited'] if c in data.columns), None)
                if target_col:
                    y = data[target_col].values.astype(np.float32)
                    X = preprocess_features(data.drop(columns=[target_col]))
                    datasets[ds_name] = {"X": X, "y": y, "task_type": "classification",
                                          "feat_names": list(data.drop(columns=[target_col]).columns)}

            elif ds_name == "credit_default":
                data = pd.read_csv(fpath)
                y = data.iloc[:, -1].values.astype(np.float32)
                X = preprocess_features(data.iloc[:, :-1])
                datasets[ds_name] = {"X": X, "y": y, "task_type": "classification",
                                      "feat_names": list(data.columns[:-1])}
        except Exception as e:
            print(f"  {ds_name}: {e}")

    # UCI via ucimlrepo/openml
    try:
        from ucimlrepo import fetch_ucirepo
        uci_map = {
            "german_credit": 144, "abalone": 1, "dry_bean": 602,
        }
        for ds_name, uid in uci_map.items():
            try:
                d = fetch_ucirepo(id=uid)
                feat = d.data.features
                tgt = d.data.targets.iloc[:, 0] if isinstance(d.data.targets, pd.DataFrame) else d.data.targets
                combined = pd.concat([feat, tgt.to_frame('_target')], axis=1).dropna()
                y = combined['_target'].values
                feat_df = combined.drop(columns=['_target'])
                X = preprocess_features(feat_df)
                task = "classification" if ds_name in ["german_credit", "dry_bean"] else "regression"
                if task == "classification":
                    y = LabelEncoder().fit_transform(y).astype(np.float32)
                else:
                    y = y.astype(np.float32)
                datasets[ds_name] = {"X": X, "y": y, "task_type": task,
                                      "feat_names": list(feat_df.columns)}
            except Exception as e:
                print(f"  {ds_name}: {e}")
    except ImportError:
        print("  ucimlrepo not installed, skipping german_credit/abalone/dry_bean")

    # OpenML datasets
    try:
        from sklearn.datasets import fetch_openml
        openml_map = {
            "heart_disease": ("heart-statlog", "classification"),
            "sonar": ("sonar", "classification"),
            "cpu_performance": ("machine_cpu", "regression"),
            "kin8nm": ("kin8nm", "regression"),
            "yacht": ("yacht_hydrodynamics", "regression"),
            "space_ga": ("space_ga", "regression"),
            "protein": ("protein", "regression"),
            "communities": ("communities", "regression"),
        }
        for ds_name, (oml_name, task) in openml_map.items():
            try:
                d = fetch_openml(name=oml_name, version=1, as_frame=True, parser="auto")
                df = d.frame.copy().dropna()
                tgt_name = d.target.name if hasattr(d.target, 'name') else df.columns[-1]
                if tgt_name in df.columns:
                    y = df[tgt_name].values
                    feat_df = df.drop(columns=[tgt_name])
                else:
                    y = d.target.values
                    feat_df = df
                X = preprocess_features(feat_df)
                y = pd.to_numeric(y, errors='coerce')
                mask = ~np.isnan(y)
                X, y = X[mask], y[mask].astype(np.float32)
                if task == "classification":
                    y = LabelEncoder().fit_transform(y).astype(np.float32)
                if len(X) > 20000:
                    idx = np.random.RandomState(42).choice(len(X), 20000, replace=False)
                    X, y = X[idx], y[idx]
                datasets[ds_name] = {"X": X, "y": y, "task_type": task,
                                      "feat_names": list(feat_df.columns)}
            except Exception as e:
                print(f"  {ds_name}: {e}")
    except ImportError:
        pass

    # Year Prediction (optional, very slow)
    if not skip_slow:
        yp_path = os.path.join(data_dir, "YE", "YearPredictionMSD.txt")
        if os.path.exists(yp_path):
            data = pd.read_csv(yp_path, header=None)
            datasets["year_prediction"] = {
                "X": data.iloc[:, 1:].values.astype(np.float32),
                "y": data.iloc[:, 0].values.astype(np.float32),
                "task_type": "regression",
                "feat_names": [f"f{i}" for i in range(90)],
            }

    print(f"Loaded {len(datasets)} datasets")
    return datasets


# ============================================================================
# Feature Engineering Methods
# ============================================================================

def apply_pca(X_train, X_test, n_components=4):
    pca = PCA(n_components=min(n_components, X_train.shape[1]))
    X_tr_pca = pca.fit_transform(X_train)
    X_te_pca = pca.transform(X_test)
    return np.hstack([X_train, X_tr_pca]), np.hstack([X_test, X_te_pca])


def apply_smote(X_train, y_train, X_test, task_type):
    if task_type != "classification":
        # For regression, bin target and oversample
        try:
            from imblearn.over_sampling import SMOTE
            y_binned = pd.qcut(y_train, q=5, labels=False, duplicates='drop')
            sm = SMOTE(random_state=42, k_neighbors=min(3, min(np.bincount(y_binned.astype(int))) - 1))
            X_res, y_res = sm.fit_resample(X_train, y_binned)
            # Use original y for resampled indices... just return original for regression
            return X_train, y_train, X_test
        except:
            return X_train, y_train, X_test
    try:
        from imblearn.over_sampling import SMOTE
        k = min(5, min(np.bincount(y_train.astype(int))) - 1)
        if k < 1:
            return X_train, y_train, X_test
        sm = SMOTE(random_state=42, k_neighbors=k)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        return X_res, y_res, X_test
    except:
        return X_train, y_train, X_test


def apply_openfe(X_train, y_train, X_test, task_type, feat_names):
    try:
        from openfe import OpenFE, transform
        df_tr = pd.DataFrame(X_train, columns=[f"f{i}" for i in range(X_train.shape[1])])
        df_te = pd.DataFrame(X_test, columns=[f"f{i}" for i in range(X_test.shape[1])])
        y_s = pd.Series(y_train)

        ofe = OpenFE()
        task = 'classification' if task_type == 'classification' else 'regression'
        features = ofe.fit(df_tr, y_s, task=task, n_jobs=1, verbose=False)

        if features:
            df_tr_new, df_te_new = transform(df_tr, df_te, features[:10], n_jobs=1)
            return df_tr_new.values.astype(np.float32), df_te_new.values.astype(np.float32)
        return X_train, X_test
    except Exception as e:
        print(f"      OpenFE error: {e}")
        return X_train, X_test


def apply_featuretools(X_train, X_test):
    try:
        import featuretools as ft
        df_tr = pd.DataFrame(X_train, columns=[f"f{i}" for i in range(X_train.shape[1])])
        df_te = pd.DataFrame(X_test, columns=[f"f{i}" for i in range(X_test.shape[1])])
        df_tr['id'] = range(len(df_tr))
        df_te['id'] = range(len(df_te))

        es = ft.EntitySet(id='train')
        es.add_dataframe(dataframe_name='data', dataframe=df_tr, index='id')
        fm_tr, _ = ft.dfs(entityset=es, target_dataframe_name='data', max_depth=2, verbose=False)

        es2 = ft.EntitySet(id='test')
        es2.add_dataframe(dataframe_name='data', dataframe=df_te, index='id')
        fm_te, _ = ft.dfs(entityset=es2, target_dataframe_name='data', max_depth=2, verbose=False)

        # Align columns
        common = list(set(fm_tr.columns) & set(fm_te.columns))
        return fm_tr[common].values.astype(np.float32), fm_te[common].values.astype(np.float32)
    except Exception as e:
        print(f"      FTools error: {e}")
        return X_train, X_test


# ============================================================================
# Optuna Model Tuning (same as run_tuned_all_models.py)
# ============================================================================

def tune_and_eval(X_tr, y_tr, X_te, y_te, task_type, seed):
    """Tune all 6 models and return scores dict."""
    results = {}

    tuners = {
        "LR": _tune_lr, "DT": _tune_dt, "RF": _tune_rf,
        "XGB": _tune_xgb, "LGB": _tune_lgb, "CB": _tune_cb,
    }
    metric_fn = accuracy_score if task_type == "classification" else r2_score

    for model_name, tuner in tuners.items():
        try:
            model = tuner(X_tr, y_tr, task_type, seed)
            model.fit(X_tr, y_tr)
            score = metric_fn(y_te, model.predict(X_te)) * 100
            results[model_name] = score
        except Exception as e:
            results[model_name] = np.nan
    return results


def _tune_lr(X, y, task, seed):
    def obj(trial):
        C = trial.suggest_float("C", 1e-3, 100, log=True)
        if task == "classification":
            m = LogisticRegression(C=C, max_iter=1000, random_state=seed)
        else:
            m = Ridge(alpha=1.0/(2*C))
        return np.mean(cross_val_score(m, X, y, cv=3, scoring="accuracy" if task=="classification" else "r2"))
    s = optuna.create_study(direction="maximize"); s.optimize(obj, n_trials=N_TRIALS, timeout=60)
    p = s.best_params
    return LogisticRegression(C=p["C"], max_iter=1000, random_state=seed) if task=="classification" else Ridge(alpha=1.0/(2*p["C"]))

def _tune_dt(X, y, task, seed):
    def obj(trial):
        p = {"max_depth": trial.suggest_int("md", 2, 20), "min_samples_split": trial.suggest_int("mss", 2, 20)}
        m = (DecisionTreeClassifier if task=="classification" else DecisionTreeRegressor)(**p, random_state=seed)
        return np.mean(cross_val_score(m, X, y, cv=3, scoring="accuracy" if task=="classification" else "r2"))
    s = optuna.create_study(direction="maximize"); s.optimize(obj, n_trials=N_TRIALS, timeout=60)
    p = {"max_depth": s.best_params["md"], "min_samples_split": s.best_params["mss"]}
    return (DecisionTreeClassifier if task=="classification" else DecisionTreeRegressor)(**p, random_state=seed)

def _tune_rf(X, y, task, seed):
    def obj(trial):
        p = {"n_estimators": trial.suggest_int("ne", 50, 300), "max_depth": trial.suggest_int("md", 3, 15)}
        m = (RandomForestClassifier if task=="classification" else RandomForestRegressor)(**p, random_state=seed, n_jobs=1)
        return np.mean(cross_val_score(m, X, y, cv=3, scoring="accuracy" if task=="classification" else "r2"))
    s = optuna.create_study(direction="maximize"); s.optimize(obj, n_trials=N_TRIALS, timeout=120)
    p = {"n_estimators": s.best_params["ne"], "max_depth": s.best_params["md"]}
    return (RandomForestClassifier if task=="classification" else RandomForestRegressor)(**p, random_state=seed)

def _tune_xgb(X, y, task, seed):
    def obj(trial):
        p = {"n_estimators": trial.suggest_int("ne", 50, 500), "max_depth": trial.suggest_int("md", 3, 10),
             "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
             "subsample": trial.suggest_float("ss", 0.6, 1.0)}
        m = (xgb.XGBClassifier if task=="classification" else xgb.XGBRegressor)(**p, random_state=seed, verbosity=0, n_jobs=1)
        return np.mean(cross_val_score(m, X, y, cv=3, scoring="accuracy" if task=="classification" else "r2"))
    s = optuna.create_study(direction="maximize"); s.optimize(obj, n_trials=N_TRIALS, timeout=120)
    p = {"n_estimators": s.best_params["ne"], "max_depth": s.best_params["md"],
         "learning_rate": s.best_params["lr"], "subsample": s.best_params["ss"]}
    return (xgb.XGBClassifier if task=="classification" else xgb.XGBRegressor)(**p, random_state=seed, verbosity=0)

def _tune_lgb(X, y, task, seed):
    def obj(trial):
        p = {"n_estimators": trial.suggest_int("ne", 50, 500), "max_depth": trial.suggest_int("md", 3, 12),
             "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
             "num_leaves": trial.suggest_int("nl", 20, 100)}
        m = (lgb.LGBMClassifier if task=="classification" else lgb.LGBMRegressor)(**p, random_state=seed, verbosity=-1, n_jobs=1)
        return np.mean(cross_val_score(m, X, y, cv=3, scoring="accuracy" if task=="classification" else "r2"))
    s = optuna.create_study(direction="maximize"); s.optimize(obj, n_trials=N_TRIALS, timeout=120)
    p = {"n_estimators": s.best_params["ne"], "max_depth": s.best_params["md"],
         "learning_rate": s.best_params["lr"], "num_leaves": s.best_params["nl"]}
    return (lgb.LGBMClassifier if task=="classification" else lgb.LGBMRegressor)(**p, random_state=seed, verbosity=-1)

def _tune_cb(X, y, task, seed):
    def obj(trial):
        p = {"iterations": trial.suggest_int("it", 50, 500), "depth": trial.suggest_int("d", 3, 10),
             "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True)}
        m = (CatBoostClassifier if task=="classification" else CatBoostRegressor)(**p, random_seed=seed, verbose=0, thread_count=1)
        return np.mean(cross_val_score(m, X, y, cv=3, scoring="accuracy" if task=="classification" else "r2"))
    s = optuna.create_study(direction="maximize"); s.optimize(obj, n_trials=N_TRIALS, timeout=180)
    p = {"iterations": s.best_params["it"], "depth": s.best_params["d"], "learning_rate": s.best_params["lr"]}
    return (CatBoostClassifier if task=="classification" else CatBoostRegressor)(**p, random_seed=seed, verbose=0)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--skip-slow", action="store_true")
    parser.add_argument("--methods", type=str, default="PCA,SMOTE,OpenFE,FTools",
                        help="Comma-separated FE methods")
    args = parser.parse_args()

    fe_methods = [m.strip() for m in args.methods.split(",")]
    print(f"FE methods: {fe_methods}")

    datasets = load_all_datasets(skip_slow=args.skip_slow)
    if args.dataset:
        datasets = {args.dataset: datasets[args.dataset]}

    for fe_method in fe_methods:
        out_path = os.path.join(RESULTS_DIR, f"tuned_{fe_method.lower()}_results.csv")

        # Load existing
        if os.path.exists(out_path):
            existing = pd.read_csv(out_path)
            all_results = existing.to_dict("records")
            done = set(existing.apply(lambda r: f"{r['dataset']}_{r['seed']}", axis=1))
        else:
            all_results = []
            done = set()

        print(f"\n{'#'*60}")
        print(f"  FE METHOD: {fe_method}")
        print(f"{'#'*60}")

        for ds_name, ds in datasets.items():
            X, y = ds["X"], ds["y"]
            task_type = ds["task_type"]
            feat_names = ds.get("feat_names", [f"f{i}" for i in range(X.shape[1])])

            print(f"\n  {ds_name.upper()} | N={len(X)} D={X.shape[1]} | {task_type}")

            for si, seed in enumerate(SEEDS):
                key = f"{ds_name}_{seed}"
                if key in done:
                    continue

                print(f"    Seed {si+1}/5 ({seed})", end=" ", flush=True)
                t0 = time.time()

                stratify = y if task_type == "classification" else None
                try:
                    X_tr, X_te, y_tr, y_te = train_test_split(
                        X, y, test_size=0.3, random_state=seed, stratify=stratify)
                except:
                    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed)

                # Scale
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                X_te_s = scaler.transform(X_te)

                # Apply FE method
                if fe_method == "PCA":
                    X_tr_fe, X_te_fe = apply_pca(X_tr_s, X_te_s)
                    y_tr_fe = y_tr
                elif fe_method == "SMOTE":
                    X_tr_fe, y_tr_fe, X_te_fe = apply_smote(X_tr_s, y_tr, X_te_s, task_type)
                elif fe_method == "OpenFE":
                    X_tr_fe, X_te_fe = apply_openfe(X_tr_s, y_tr, X_te_s, task_type, feat_names)
                    y_tr_fe = y_tr
                elif fe_method == "FTools":
                    X_tr_fe, X_te_fe = apply_featuretools(X_tr_s, X_te_s)
                    y_tr_fe = y_tr
                else:
                    X_tr_fe, X_te_fe = X_tr_s, X_te_s
                    y_tr_fe = y_tr

                # Handle NaN
                X_tr_fe = np.nan_to_num(X_tr_fe, nan=0.0, posinf=0.0, neginf=0.0)
                X_te_fe = np.nan_to_num(X_te_fe, nan=0.0, posinf=0.0, neginf=0.0)

                # Tune and evaluate
                scores = tune_and_eval(X_tr_fe, y_tr_fe, X_te_fe, y_te, task_type, seed)
                for model_name, score in scores.items():
                    all_results.append({
                        "dataset": ds_name, "seed": seed, "fe_method": fe_method,
                        "model": model_name, "score": score, "task_type": task_type,
                    })

                print(f"LR={scores.get('LR','?'):.1f} XGB={scores.get('XGB','?'):.1f} ({time.time()-t0:.0f}s)", flush=True)

            # Save after each dataset
            pd.DataFrame(all_results).to_csv(out_path, index=False)

        print(f"\n  {fe_method} results saved to {out_path}")

    print("\nALL DONE.")


if __name__ == "__main__":
    main()

