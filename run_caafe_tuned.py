"""
CAAFE Tuned: CAAFE-generated features + Optuna-tuned 8 models.
14 datasets × 5 seeds × 8 tuned models.
Uses Ollama for CAAFE feature generation, then Optuna for downstream tuning.
Output: caafe_tuned_results.csv
"""

import os, sys, gc, time, warnings, copy
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

RESULTS_PATH = os.path.join(BASE, "caafe_tuned_results.csv")
SEEDS = [42, 123, 456, 789, 2024]
N_TRIALS = 15

from run_caafe_14ds import generate_features_ollama, run_llm_code, make_numeric

CAAFE_DS = ['wine','iris','breast_cancer','diabetes','california','adult','heart_disease',
            'sonar','cpu_performance','communities','yacht','space_ga','kin8nm','protein']

DESCS = {
    'wine': 'Wine recognition. Chemical measurements of wines from 3 cultivars.',
    'iris': 'Iris flowers. Sepal/petal measurements. Predict species.',
    'breast_cancer': 'Wisconsin breast cancer. Cell nucleus measurements.',
    'diabetes': 'Diabetes progression. Baseline variables. Predict disease progression.',
    'california': 'California housing. Block group features. Predict median house value.',
    'adult': 'Adult Census Income. Demographic features. Predict income >50K.',
    'heart_disease': 'Heart disease. Clinical features. Predict heart disease presence.',
    'sonar': 'Sonar. 60 frequency-band features. Predict mine vs rock.',
    'cpu_performance': 'CPU performance. Hardware specs. Predict relative performance.',
    'communities': 'Communities and Crime. Socio-economic features.',
    'yacht': 'Yacht Hydrodynamics. Hull dimensions. Predict residuary resistance.',
    'space_ga': 'Spatial data. 6 features. Predict continuous target.',
    'kin8nm': 'Robot arm kinematics. 8 features. Predict end-effector distance.',
    'protein': 'Protein structure. Physicochemical features. Predict RMSD.',
}


def _cv(m, X, y, task):
    return np.mean(cross_val_score(m, X, y, cv=3, scoring="accuracy" if task=="classification" else "r2"))

def tune_lr(X, y, t, s):
    def obj(tr): return _cv(LogisticRegression(C=tr.suggest_float("C",1e-3,100,log=True),max_iter=1000,random_state=s) if t=="classification" else LinearRegression(), X, y, t)
    st = optuna.create_study(direction="maximize"); st.optimize(obj, n_trials=N_TRIALS, timeout=60)
    return LogisticRegression(C=st.best_params.get("C",1.0),max_iter=1000,random_state=s) if t=="classification" else LinearRegression()

def tune_ridge(X, y, t, s):
    def obj(tr):
        a=tr.suggest_float("a",1e-4,100,log=True)
        return _cv(LogisticRegression(C=1/a,penalty='l2',max_iter=1000,random_state=s) if t=="classification" else Ridge(alpha=a), X, y, t)
    st = optuna.create_study(direction="maximize"); st.optimize(obj, n_trials=N_TRIALS, timeout=60)
    a=st.best_params["a"]
    return LogisticRegression(C=1/a,penalty='l2',max_iter=1000,random_state=s) if t=="classification" else Ridge(alpha=a)

def tune_lasso(X, y, t, s):
    def obj(tr):
        a=tr.suggest_float("a",1e-4,10,log=True)
        return _cv(LogisticRegression(C=1/a,penalty='l1',solver='saga',max_iter=2000,random_state=s) if t=="classification" else Lasso(alpha=a,max_iter=2000), X, y, t)
    st = optuna.create_study(direction="maximize"); st.optimize(obj, n_trials=N_TRIALS, timeout=60)
    a=st.best_params["a"]
    return LogisticRegression(C=1/a,penalty='l1',solver='saga',max_iter=2000,random_state=s) if t=="classification" else Lasso(alpha=a,max_iter=2000)

def tune_dt(X, y, t, s):
    def obj(tr):
        p={"max_depth":tr.suggest_int("md",2,20),"min_samples_split":tr.suggest_int("ms",2,20)}
        return _cv((DecisionTreeClassifier if t=="classification" else DecisionTreeRegressor)(**p,random_state=s), X, y, t)
    st = optuna.create_study(direction="maximize"); st.optimize(obj, n_trials=N_TRIALS, timeout=60)
    p={"max_depth":st.best_params["md"],"min_samples_split":st.best_params["ms"]}
    return (DecisionTreeClassifier if t=="classification" else DecisionTreeRegressor)(**p,random_state=s)

def tune_rf(X, y, t, s):
    def obj(tr):
        p={"n_estimators":tr.suggest_int("ne",50,300),"max_depth":tr.suggest_int("md",3,15)}
        return _cv((RandomForestClassifier if t=="classification" else RandomForestRegressor)(**p,random_state=s,n_jobs=1), X, y, t)
    st = optuna.create_study(direction="maximize"); st.optimize(obj, n_trials=N_TRIALS, timeout=120)
    p={"n_estimators":st.best_params["ne"],"max_depth":st.best_params["md"]}
    return (RandomForestClassifier if t=="classification" else RandomForestRegressor)(**p,random_state=s)

def tune_xgb(X, y, t, s):
    def obj(tr):
        p={"n_estimators":tr.suggest_int("ne",50,500),"max_depth":tr.suggest_int("md",3,10),"learning_rate":tr.suggest_float("lr",0.01,0.3,log=True),"subsample":tr.suggest_float("ss",0.6,1.0)}
        return _cv((xgb.XGBClassifier if t=="classification" else xgb.XGBRegressor)(**p,random_state=s,verbosity=0,n_jobs=1), X, y, t)
    st = optuna.create_study(direction="maximize"); st.optimize(obj, n_trials=N_TRIALS, timeout=120)
    p={"n_estimators":st.best_params["ne"],"max_depth":st.best_params["md"],"learning_rate":st.best_params["lr"],"subsample":st.best_params["ss"]}
    return (xgb.XGBClassifier if t=="classification" else xgb.XGBRegressor)(**p,random_state=s,verbosity=0)

def tune_lgb(X, y, t, s):
    def obj(tr):
        p={"n_estimators":tr.suggest_int("ne",50,500),"max_depth":tr.suggest_int("md",3,12),"learning_rate":tr.suggest_float("lr",0.01,0.3,log=True),"num_leaves":tr.suggest_int("nl",20,100)}
        return _cv((lgb.LGBMClassifier if t=="classification" else lgb.LGBMRegressor)(**p,random_state=s,verbosity=-1,n_jobs=1), X, y, t)
    st = optuna.create_study(direction="maximize"); st.optimize(obj, n_trials=N_TRIALS, timeout=120)
    p={"n_estimators":st.best_params["ne"],"max_depth":st.best_params["md"],"learning_rate":st.best_params["lr"],"num_leaves":st.best_params["nl"]}
    return (lgb.LGBMClassifier if t=="classification" else lgb.LGBMRegressor)(**p,random_state=s,verbosity=-1)

def tune_cb(X, y, t, s):
    def obj(tr):
        p={"iterations":tr.suggest_int("it",50,500),"depth":tr.suggest_int("d",3,10),"learning_rate":tr.suggest_float("lr",0.01,0.3,log=True)}
        return _cv((CatBoostClassifier if t=="classification" else CatBoostRegressor)(**p,random_seed=s,verbose=0,thread_count=1), X, y, t)
    st = optuna.create_study(direction="maximize"); st.optimize(obj, n_trials=N_TRIALS, timeout=180)
    p={"iterations":st.best_params["it"],"depth":st.best_params["d"],"learning_rate":st.best_params["lr"]}
    return (CatBoostClassifier if t=="classification" else CatBoostRegressor)(**p,random_seed=s,verbose=0)

ALL_TUNERS = {"LR_tuned": tune_lr, "Ridge_tuned": tune_ridge, "Lasso_tuned": tune_lasso,
              "DT_tuned": tune_dt, "RF_tuned": tune_rf, "XGB_tuned": tune_xgb,
              "LGB_tuned": tune_lgb, "CB_tuned": tune_cb}


def main():
    from run_baselines_28 import load_all_datasets
    ds_all = load_all_datasets()

    if os.path.exists(RESULTS_PATH):
        existing = pd.read_csv(RESULTS_PATH)
        all_results = existing.to_dict("records")
        done = set(existing.apply(lambda r: f"{r['dataset']}_{r['seed']}", axis=1))
    else:
        all_results = []
        done = set()

    for ds_name in CAAFE_DS:
        if ds_name not in ds_all:
            print(f"  {ds_name}: not found"); continue

        d = ds_all[ds_name]
        task = d['task_type']
        feat = d['features']
        tgt = d['target']

        if isinstance(feat, pd.DataFrame):
            for col in feat.columns:
                if feat[col].dtype == object:
                    feat[col] = LabelEncoder().fit_transform(feat[col].astype(str))
            feat_df = feat.copy()
        else:
            feat_df = pd.DataFrame(np.array(feat, dtype=float))

        if isinstance(tgt, pd.Series) and tgt.dtype == object:
            tgt = pd.Series(LabelEncoder().fit_transform(tgt.astype(str)))

        df_full = feat_df.copy()
        df_full['target'] = np.array(tgt, dtype=float)
        df_full = df_full.dropna()
        if len(df_full) > 15000:
            df_full = df_full.sample(15000, random_state=42)

        print(f"\n{'='*50}")
        print(f"  {ds_name}: {df_full.shape}, {task}")
        print(f"{'='*50}")

        metric_fn = accuracy_score if task == "classification" else r2_score

        for si, seed in enumerate(SEEDS):
            key = f"{ds_name}_{seed}"
            if key in done: continue
            print(f"  Seed {si+1}/5 ({seed})", flush=True)
            t0 = time.time()

            stratify = df_full['target'] if task == 'classification' else None
            try:
                df_tr, df_te = train_test_split(df_full, test_size=0.3, random_state=seed, stratify=stratify)
            except:
                df_tr, df_te = train_test_split(df_full, test_size=0.3, random_state=seed)
            df_tr = df_tr.reset_index(drop=True); df_te = df_te.reset_index(drop=True)
            y_tr = df_tr['target'].values.astype(float)
            y_te = df_te['target'].values.astype(float)

            # Generate CAAFE features
            try:
                code = generate_features_ollama(df_tr.copy(), DESCS.get(ds_name,''), 'target', task, iterations=3)
                df_tr_fe = run_llm_code(code, df_tr.drop(columns=['target']))
                df_te_fe = run_llm_code(code, df_te.drop(columns=['target']))
                X_tr = np.nan_to_num(StandardScaler().fit_transform(make_numeric(df_tr_fe).values.astype(float)))
                sc = StandardScaler().fit(make_numeric(df_tr_fe).values.astype(float))
                X_te = np.nan_to_num(sc.transform(make_numeric(df_te_fe).values.astype(float)))
            except Exception as e:
                print(f"    CAAFE err: {e}", flush=True)
                X_tr = np.nan_to_num(StandardScaler().fit_transform(make_numeric(df_tr.drop(columns=['target'])).values.astype(float)))
                sc = StandardScaler().fit(make_numeric(df_tr.drop(columns=['target'])).values.astype(float))
                X_te = np.nan_to_num(sc.transform(make_numeric(df_te.drop(columns=['target'])).values.astype(float)))

            # Tune and evaluate all 8 models
            for m_name, tuner in ALL_TUNERS.items():
                try:
                    model = tuner(X_tr, y_tr, task, seed)
                    model.fit(X_tr, y_tr)
                    score = metric_fn(y_te, model.predict(X_te)) * 100
                    print(f"    {m_name}: {score:.2f}", flush=True)
                except Exception as e:
                    score = np.nan
                    print(f"    {m_name}: failed", flush=True)
                all_results.append({"dataset": ds_name, "seed": seed, "method": "caafe",
                                    "model": m_name, "score": score, "task_type": task})

            print(f"    Done ({time.time()-t0:.0f}s)", flush=True)
            gc.collect()

        pd.DataFrame(all_results).to_csv(RESULTS_PATH, index=False)

    print("\nALL DONE.")


if __name__ == "__main__":
    main()
