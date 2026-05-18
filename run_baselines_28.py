"""
Baseline comparison experiments for MPT defense.
Runs PCA, SMOTE, OpenFE, FeatureTools on all 28 target datasets.
Same preprocessing, splits, seeds, and downstream models as MPT experiments.

Usage:
    python run_baselines_28.py                    # Run all
    python run_baselines_28.py --dataset wine     # Single dataset
    python run_baselines_28.py --method openfe    # Single method
    python run_baselines_28.py --skip-openfe      # Skip OpenFE (slow)
"""

import os, sys, gc, time, warnings, argparse, signal, threading
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, PowerTransformer
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.datasets import (load_wine, load_diabetes, load_breast_cancer,
                               fetch_california_housing)
from scipy.stats import skew

try:
    import xgboost as xgb; XGB = True
except ImportError: XGB = False

warnings.filterwarnings('ignore')


# ============================================================================
# Native-level stdout/stderr suppression
# ----------------------------------------------------------------------------
# OpenFE calls LightGBM which spams [LightGBM] [Warning]/[Info] lines straight
# to the C-level file descriptors. Python's warnings.filterwarnings and
# logging filters cannot catch those. We swap the underlying FDs for os.devnull
# only during the OpenFE fit/transform block so the log file stays readable
# and the CPU isn't wasted on serialising gigabytes of warning text.
# ============================================================================
class _SuppressNativeOutput:
    """Thread-safe native stdout/stderr suppressor with emergency restore.

    Why this exists: os.dup2 is process-global, so a worker thread that
    enters suppression also blinds the main thread. If the worker then
    stalls inside a native library, the main thread's timeout `print`
    disappears into /dev/null too. We serialise enter/exit with a lock
    and expose `force_restore` so the timeout path in run_openfe_baseline
    can unstick stdout before printing its diagnostic.
    """
    _lock = threading.Lock()
    _saved = None  # (stdout_fd, stderr_fd, devnull) when active

    def __enter__(self):
        self._acquired = _SuppressNativeOutput._lock.acquire(blocking=False)
        if not self._acquired:
            return self
        self._devnull = open(os.devnull, 'w')
        sys.stdout.flush()
        sys.stderr.flush()
        self._saved_stdout_fd = os.dup(sys.stdout.fileno())
        self._saved_stderr_fd = os.dup(sys.stderr.fileno())
        os.dup2(self._devnull.fileno(), sys.stdout.fileno())
        os.dup2(self._devnull.fileno(), sys.stderr.fileno())
        _SuppressNativeOutput._saved = (self._saved_stdout_fd,
                                        self._saved_stderr_fd,
                                        self._devnull)
        return self

    def __exit__(self, exc_type, exc, tb):
        if not getattr(self, '_acquired', False):
            return False
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            os.dup2(self._saved_stdout_fd, sys.stdout.fileno())
            os.dup2(self._saved_stderr_fd, sys.stderr.fileno())
            os.close(self._saved_stdout_fd)
            os.close(self._saved_stderr_fd)
            self._devnull.close()
        finally:
            _SuppressNativeOutput._saved = None
            try:
                _SuppressNativeOutput._lock.release()
            except RuntimeError:
                pass
        return False

    @classmethod
    def force_restore(cls):
        """Restore real stdout/stderr even if the owning thread is stuck."""
        saved = cls._saved
        if saved is None:
            return
        stdout_fd, stderr_fd, devnull = saved
        try:
            os.dup2(stdout_fd, sys.stdout.fileno())
            os.dup2(stderr_fd, sys.stderr.fileno())
        except Exception:
            pass
        try:
            os.close(stdout_fd)
        except Exception:
            pass
        try:
            os.close(stderr_fd)
        except Exception:
            pass
        try:
            devnull.close()
        except Exception:
            pass
        cls._saved = None
        try:
            cls._lock.release()
        except RuntimeError:
            pass


# ============================================================================
# Config
# ============================================================================
SEEDS = [42, 123, 456, 789, 2024]
BASE = os.path.dirname(os.path.abspath(__file__))
OPENML = os.path.join(BASE, 'new_dataset', 'openml')
NEWDS = os.path.join(BASE, 'new_dataset')
RESULTS_DIR = os.path.join(BASE, 'baseline_results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# 28 target datasets
REG_DATASETS = ['abalone', 'california', 'cpu_performance', 'ct_slice', 'diabetes',
                'insurance', 'kin8nm', 'protein', 'skillcraft', 'space_ga', 'yacht',
                'communities', 'bike_sharing', 'tecator', 'mercedes_benz']
CLS_DATASETS = ['adult', 'airfoil', 'auto_mpg', 'breast_cancer', 'churn', 'concrete',
                'credit_default', 'digits_5v8', 'energy_efficiency', 'gas_sensor',
                'glass', 'har', 'heart_disease', 'iris', 'isolet', 'jasmine', 'madeline',
                'mfeat_fourier', 'musk', 'parkinsons', 'segment', 'semeion', 'servo',
                'sonar', 'vehicle', 'volkert', 'vowel', 'wine', 'wine_quality',
                'arrhythmia', 'dry_bean', 'german_credit']
# Added 2026-04-11: year_prediction (reg), dry_bean/german_credit/iris (cls)
REG_DATASETS = REG_DATASETS + ['year_prediction']

# Large/high-dim datasets last (OpenFE slow)
_SLOW = {'ct_slice', 'gas_sensor', 'isolet', 'har', 'volkert', 'mercedes_benz',
         'year_prediction', 'dry_bean'}
ALL_DATASETS = [d for d in REG_DATASETS + CLS_DATASETS if d not in _SLOW] + \
               [d for d in REG_DATASETS + CLS_DATASETS if d in _SLOW]


# ============================================================================
# Dataset Loading (same as run_defense_all.py)
# ============================================================================
def load_all_datasets():
    datasets = {}

    # --- sklearn built-in ---
    d = load_wine()
    datasets['wine'] = {'features': pd.DataFrame(d.data, columns=d.feature_names),
                        'target': pd.Series(d.target), 'task_type': 'classification'}

    d = load_breast_cancer()
    datasets['breast_cancer'] = {'features': pd.DataFrame(d.data, columns=d.feature_names),
                                  'target': pd.Series(d.target), 'task_type': 'classification'}

    d = load_diabetes()
    datasets['diabetes'] = {'features': pd.DataFrame(d.data, columns=d.feature_names),
                             'target': pd.Series(d.target), 'task_type': 'regression'}

    try:
        d = fetch_california_housing()
        datasets['california'] = {'features': pd.DataFrame(d.data, columns=d.feature_names),
                                   'target': pd.Series(d.target), 'task_type': 'regression'}
    except: pass

    # --- sklearn iris (added 2026-04-11) ---
    try:
        from sklearn.datasets import load_iris
        d = load_iris()
        datasets['iris'] = {'features': pd.DataFrame(d.data, columns=d.feature_names),
                            'target': pd.Series(d.target), 'task_type': 'classification'}
    except: pass

    # --- CSV from openml folder ---
    openml_datasets = {
        # Regression
        'abalone': 'regression', 'cpu_performance': 'regression',
        'kin8nm': 'regression', 'protein': 'regression',
        'space_ga': 'regression', 'yacht': 'regression',
        'skillcraft': 'regression', 'communities': 'regression',
        'bike_sharing': 'regression', 'tecator': 'regression',
        'mercedes_benz': 'regression',
        # Fixed: airfoil/servo/energy_efficiency are regression datasets (previously mislabeled as classification)
        'airfoil': 'regression', 'servo': 'regression',
        'energy_efficiency': 'regression',
        # Fixed: auto_mpg and concrete replaced with real UCI regression data
        'auto_mpg': 'regression', 'concrete': 'regression',
        # Classification
        'digits_5v8': 'classification',
        'gas_sensor': 'classification',
        'glass': 'classification', 'har': 'classification',
        'heart_disease': 'classification', 'isolet': 'classification',
        'jasmine': 'classification', 'madeline': 'classification',
        'mfeat_fourier': 'classification', 'musk': 'classification',
        'parkinsons': 'classification', 'segment': 'classification',
        'semeion': 'classification',
        'sonar': 'classification', 'vehicle': 'classification',
        'volkert': 'classification', 'vowel': 'classification',
        'wine_quality': 'classification', 'arrhythmia': 'classification',
    }

    for name, task in openml_datasets.items():
        fixed_path = os.path.join(OPENML, f'{name}_fixed.csv')
        path = os.path.join(OPENML, f'{name}.csv')
        use_path = fixed_path if os.path.exists(fixed_path) else path
        if not os.path.exists(use_path):
            print(f"  [SKIP] {name}: file not found at {use_path}")
            continue
        try:
            df = pd.read_csv(use_path)
            datasets[name] = {'features': df.iloc[:, :-1], 'target': df.iloc[:, -1],
                              'task_type': task}
        except Exception as e:
            print(f"  [SKIP] {name}: {e}")

    # --- Special datasets ---
    # Insurance
    ins_path = os.path.join(NEWDS, 'IN', 'insurance.csv')
    if os.path.exists(ins_path):
        df = pd.read_csv(ins_path)
        tc = next((c for c in ['charges', 'premium', 'cost'] if c in df.columns), None)
        if tc:
            datasets['insurance'] = {'features': df.drop(tc, axis=1), 'target': df[tc],
                                     'task_type': 'regression'}

    # Churn
    ch_path = os.path.join(NEWDS, 'CH', 'churn.csv')
    if os.path.exists(ch_path):
        df = pd.read_csv(ch_path)
        tc = next((c for c in ['Churn', 'churn', 'Exited'] if c in df.columns), None)
        if tc:
            datasets['churn'] = {'features': df.drop(tc, axis=1), 'target': df[tc],
                                 'task_type': 'classification'}

    # Adult
    ad_path = os.path.join(NEWDS, 'AD', 'adult.data')
    at_path = os.path.join(NEWDS, 'AD', 'adult.test')
    if os.path.exists(ad_path) and os.path.exists(at_path):
        cols = ['age', 'workclass', 'fnlwgt', 'education', 'education-num',
                'marital-status', 'occupation', 'relationship', 'race', 'sex',
                'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']
        tr = pd.read_csv(ad_path, header=None, na_values=' ?'); tr.columns = cols
        te = pd.read_csv(at_path, header=None, na_values=' ?', skiprows=1); te.columns = cols
        te['income'] = te['income'].str.rstrip('.')
        data = pd.concat([tr, te]).dropna().reset_index(drop=True)
        data['income'] = (data['income'].str.strip() == '>50K').astype(int)
        datasets['adult'] = {'features': data.drop('income', axis=1), 'target': data['income'],
                             'task_type': 'classification'}

    # Credit Default
    dc_path = os.path.join(NEWDS, 'DC', 'default of credit card clients.csv')
    if os.path.exists(dc_path):
        df = pd.read_csv(dc_path)
        datasets['credit_default'] = {'features': df.iloc[:, :-1], 'target': df.iloc[:, -1],
                                      'task_type': 'classification'}

    # CT Slice
    ct_path = os.path.join(NEWDS, 'CT', 'slice_localization_data.csv')
    if os.path.exists(ct_path):
        df = pd.read_csv(ct_path)
        datasets['ct_slice'] = {'features': df.iloc[:, :-1], 'target': df.iloc[:, -1],
                                'task_type': 'regression'}

    # SkillCraft (might already be loaded from openml)
    if 'skillcraft' not in datasets:
        sc_path = os.path.join(NEWDS, 'SC', 'skillcraft.csv')
        if os.path.exists(sc_path):
            df = pd.read_csv(sc_path)
            datasets['skillcraft'] = {'features': df.iloc[:, :-1], 'target': df.iloc[:, -1],
                                      'task_type': 'regression'}

    # Year Prediction (added 2026-04-11)
    yp_path = os.path.join(NEWDS, 'YE', 'YearPredictionMSD.txt')
    if os.path.exists(yp_path):
        try:
            df = pd.read_csv(yp_path, header=None, engine='python')
            datasets['year_prediction'] = {'features': df.iloc[:, 1:].copy(),
                                           'target': df.iloc[:, 0].copy(),
                                           'task_type': 'regression'}
        except Exception as e:
            print(f"  [SKIP] year_prediction: {e}")

    # Dry Bean (added 2026-04-11)
    if 'dry_bean' not in datasets:
        try:
            import urllib.request, zipfile
            dry_bean_dir = os.path.join(NEWDS, 'DB')
            os.makedirs(dry_bean_dir, exist_ok=True)
            zp = os.path.join(dry_bean_dir, 'DryBeanDataset.zip')
            if not os.path.exists(zp):
                url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00602/DryBeanDataset.zip'
                urllib.request.urlretrieve(url, zp)
            with zipfile.ZipFile(zp, 'r') as z:
                for n in z.namelist():
                    if n.endswith('.xlsx'):
                        with z.open(n) as f:
                            data = pd.read_excel(f)
                        break
            datasets['dry_bean'] = {'features': data.drop('Class', axis=1),
                                    'target': data['Class'],
                                    'task_type': 'classification'}
        except Exception as e:
            print(f"  [SKIP] dry_bean: {e}")

    # German Credit (added 2026-04-11): prefer local file, fallback to ucimlrepo
    if 'german_credit' not in datasets:
        gc_local = os.path.join(NEWDS, 'CS', 'german.data-numeric')
        if os.path.exists(gc_local):
            try:
                df = pd.read_csv(gc_local, sep=r'\s+', header=None, engine='python')
                feats = df.iloc[:, :-1]
                feats.columns = [f'f{i}' for i in range(feats.shape[1])]
                target = (df.iloc[:, -1] == 1).astype(int)  # 1=good→1, 2=bad→0
                datasets['german_credit'] = {'features': feats, 'target': target,
                                             'task_type': 'classification'}
            except Exception as e:
                print(f"  [SKIP] german_credit local: {e}")
        else:
            try:
                from ucimlrepo import fetch_ucirepo
                g = fetch_ucirepo(id=144)
                f = g.data.features
                t = g.data.targets
                t = t.iloc[:, 0] if isinstance(t, pd.DataFrame) else t
                tt = pd.Series(t)
                if set(sorted(tt.unique())) == {1, 2}:
                    tt = (tt == 1).astype(int)
                datasets['german_credit'] = {'features': f, 'target': tt,
                                             'task_type': 'classification'}
            except Exception as e:
                print(f"  [SKIP] german_credit: {e}")

    # Abalone fallback: ucimlrepo or arff
    if 'abalone' not in datasets:
        try:
            from ucimlrepo import fetch_ucirepo
            ab = fetch_ucirepo(id=1)
            f = ab.data.features
            t = ab.data.targets.iloc[:, 0] if isinstance(ab.data.targets, pd.DataFrame) else ab.data.targets
            c = pd.concat([f, t.to_frame('rings')], axis=1).dropna()
            datasets['abalone'] = {'features': c.iloc[:, :-1], 'target': c.iloc[:, -1],
                                   'task_type': 'regression'}
        except:
            ab_path = os.path.join(NEWDS, 'AB', 'AB.arff')
            if os.path.exists(ab_path):
                from scipy.io import arff
                data, meta = arff.loadarff(ab_path)
                df = pd.DataFrame(data)
                for c in df.columns:
                    if df[c].dtype == object:
                        df[c] = df[c].str.decode('utf-8')
                datasets['abalone'] = {'features': df.iloc[:, :-1],
                                       'target': df.iloc[:, -1].astype(float),
                                       'task_type': 'regression'}

    return datasets


# ============================================================================
# Preprocessing (identical to run_all.py)
# ============================================================================
def preprocess(features_df, target_series, task_type, cat_threshold=20):
    fc = features_df.copy()
    num_cols = [c for c in fc.columns
                if fc[c].dtype != 'object' and fc[c].dtype.name != 'category'
                and fc[c].nunique() > cat_threshold]
    cat_cols = [c for c in fc.columns if c not in num_cols]

    parts = []
    if cat_cols:
        for c in cat_cols:
            parts.append(LabelEncoder().fit_transform(fc[c].astype(str)).reshape(-1, 1))
    if num_cols:
        transformed = []
        for c in num_cols:
            col_data = fc[[c]].dropna()
            if len(col_data) > 20 and abs(skew(col_data.values.flatten())) > 1.0:
                try:
                    transformed.append(PowerTransformer(method='yeo-johnson').fit_transform(col_data))
                except:
                    transformed.append(col_data.values)
            else:
                transformed.append(col_data.values)
        parts.insert(0, StandardScaler().fit_transform(np.hstack(transformed)))

    X = np.hstack(parts) if parts else np.empty((len(features_df), 0))
    ts = None
    if task_type == 'regression':
        ts = StandardScaler()
        y = ts.fit_transform(target_series.values.reshape(-1, 1)).flatten()
    else:
        y = LabelEncoder().fit_transform(target_series.astype(str))
    return X, y, ts


# ============================================================================
# Downstream Models (same as run_all.py)
# ============================================================================
def get_models(task_type, seed, only_models=None):
    from sklearn.linear_model import Ridge, Lasso
    try:
        import lightgbm as _lgb
    except ImportError:
        _lgb = None
    try:
        from catboost import CatBoostClassifier as _CBC, CatBoostRegressor as _CBR
    except ImportError:
        _CBC = _CBR = None
    if task_type == 'classification':
        m = {'LR': LogisticRegression(max_iter=1000, random_state=seed),
             'Ridge': LogisticRegression(max_iter=1000, penalty='l2', C=1.0, random_state=seed),
             'Lasso': LogisticRegression(max_iter=1000, penalty='l1', solver='saga', C=1.0, random_state=seed),
             'DT': DecisionTreeClassifier(random_state=seed, max_depth=30),
             'RF': RandomForestClassifier(random_state=seed)}
        if _lgb is not None:
            m['LGB'] = _lgb.LGBMClassifier(n_estimators=100, random_state=seed, verbosity=-1)
        if _CBC is not None:
            m['CB'] = _CBC(iterations=100, random_seed=seed, verbose=0)
        if XGB:
            m['XGB'] = xgb.XGBClassifier(random_state=seed, use_label_encoder=False,
                                          eval_metric='logloss', verbosity=0)
    else:
        m = {'LR': LinearRegression(),
             'Ridge': Ridge(alpha=1.0, random_state=seed),
             'Lasso': Lasso(alpha=0.01, max_iter=5000, random_state=seed),
             'DT': DecisionTreeRegressor(random_state=seed, max_depth=30),
             'RF': RandomForestRegressor(random_state=seed)}
        if _lgb is not None:
            m['LGB'] = _lgb.LGBMRegressor(n_estimators=100, random_state=seed, verbosity=-1)
        if _CBR is not None:
            m['CB'] = _CBR(iterations=100, random_seed=seed, verbose=0)
        if XGB:
            m['XGB'] = xgb.XGBRegressor(random_state=seed, verbosity=0)
    if only_models:
        m = {k: v for k, v in m.items() if k in only_models}
    return m


def eval_features(X_tr, y_tr, X_te, y_te, task_type, seed, ts=None, only_models=None):
    """Evaluate feature set with downstream models. Returns list of dicts."""
    # Ensure no NaN/Inf in features
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
    metric_name = "Accuracy" if task_type == 'classification' else "R2"
    rows = []
    for mn, model in get_models(task_type, seed, only_models=only_models).items():
        try:
            y_tr_fit, y_te_eval = y_tr, y_te
            _xgb_le = None
            # XGB multiclass: re-encode labels to 0..n-1 to avoid sklearn wrapper bug
            if mn == 'XGB' and task_type == 'classification':
                _xgb_le = LabelEncoder()
                y_tr_fit = _xgb_le.fit_transform(y_tr)
            model.fit(X_tr, y_tr_fit)
            preds = model.predict(X_te)
            if _xgb_le is not None:
                preds = _xgb_le.inverse_transform(preds)
            if task_type == 'regression' and ts:
                yt = ts.inverse_transform(y_te_eval.reshape(-1, 1)).flatten()
                pe = ts.inverse_transform(preds.reshape(-1, 1)).flatten()
            else:
                yt, pe = y_te_eval, preds
            score = (accuracy_score(yt, pe) * 100 if task_type == 'classification'
                     else r2_score(yt, pe) * 100)
            rows.append({'Model': mn, metric_name: score, 'Seed': seed})
        except Exception as e:
            print(f"      {mn}: {e}")
    return rows


# ============================================================================
# Baseline Methods
# ============================================================================

def run_pca_baseline(X_tr, y_tr, X_te, y_te, task_type, seed, ts):
    """PCA: 4 components combined with original features."""
    n_components = min(4, X_tr.shape[1])
    pca = PCA(n_components=n_components, random_state=seed)
    pca_tr = pca.fit_transform(X_tr)
    pca_te = pca.transform(X_te)
    # Combined: Original + PCA features
    X_tr_comb = np.hstack([X_tr, pca_tr])
    X_te_comb = np.hstack([X_te, pca_te])
    rows = eval_features(X_tr_comb, y_tr, X_te_comb, y_te, task_type, seed, ts)
    for r in rows:
        r['Method'] = 'PCA'
    return rows


def _drop_tiny_classes(X_tr, y_tr, min_count=2):
    """Drop samples from classes with fewer than min_count members in y_tr.
    Returns (X_tr_filtered, y_tr_filtered, kept_mask). If fewer than 2 classes
    remain after filtering, returns None, None, None.
    """
    unique, counts = np.unique(y_tr, return_counts=True)
    keep_classes = set(unique[counts >= min_count].tolist())
    if len(keep_classes) < 2:
        return None, None, None
    mask = np.isin(y_tr, list(keep_classes))
    return X_tr[mask], y_tr[mask], mask


def run_smote_baseline(X_tr, y_tr, X_te, y_te, task_type, seed, ts):
    """SMOTE: Oversample minority class. For regression, bin targets first."""
    try:
        from imblearn.over_sampling import SMOTE, RandomOverSampler

        if task_type == 'regression':
            # For regression: bin targets into 5 groups, apply SMOTE, use original continuous targets
            n_bins = min(5, len(np.unique(y_tr)))
            if n_bins < 2:
                n_bins = 2
            bins = pd.qcut(y_tr, q=n_bins, labels=False, duplicates='drop')
            unique_bins, bin_counts = np.unique(bins, return_counts=True)
            if len(unique_bins) < 2:
                print(f"only {len(unique_bins)} bin")
                return []
            min_count = bin_counts.min()
            k_neighbors = min(5, min_count - 1)
            if k_neighbors < 1:
                k_neighbors = 1
            sm = SMOTE(random_state=seed, k_neighbors=k_neighbors)
            X_res, y_res_bins = sm.fit_resample(X_tr, bins)
            # For the augmented samples, use the original target values (SMOTE interpolates features)
            # Original samples keep their targets; new samples get interpolated targets
            y_res = np.zeros(len(X_res))
            y_res[:len(y_tr)] = y_tr
            # For new samples, find nearest original sample and use its target
            from sklearn.neighbors import NearestNeighbors
            nn = NearestNeighbors(n_neighbors=1).fit(X_tr)
            if len(X_res) > len(X_tr):
                new_X = X_res[len(X_tr):]
                _, indices = nn.kneighbors(new_X)
                y_res[len(y_tr):] = y_tr[indices.flatten()]
        else:
            # Classification: drop tiny classes first, then SMOTE
            _X = X_tr; _y = y_tr
            unique, counts = np.unique(_y, return_counts=True)
            if counts.min() < 2:
                _X, _y, _ = _drop_tiny_classes(_X, _y, min_count=2)
                if _X is None:
                    print(f"      SMOTE: all classes <2 after filter, fallback ROS")
                    ros = RandomOverSampler(random_state=seed)
                    try:
                        X_res, y_res = ros.fit_resample(X_tr, y_tr)
                    except Exception:
                        return []
                    rows = eval_features(X_res, y_res, X_te, y_te, task_type, seed, ts)
                    for r in rows: r['Method'] = 'SMOTE'
                    return rows
                unique, counts = np.unique(_y, return_counts=True)
            if len(unique) < 2:
                print(f"only {len(unique)} class")
                return []
            min_count = counts.min()
            k_neighbors = min(5, min_count - 1)
            if k_neighbors < 1:
                k_neighbors = 1
            try:
                sm = SMOTE(random_state=seed, k_neighbors=k_neighbors)
                X_res, y_res = sm.fit_resample(_X, _y)
            except Exception as _e:
                print(f"      SMOTE err ({_e}), fallback ROS")
                ros = RandomOverSampler(random_state=seed)
                X_res, y_res = ros.fit_resample(_X, _y)
        rows = eval_features(X_res, y_res, X_te, y_te, task_type, seed, ts)
        for r in rows:
            r['Method'] = 'SMOTE'
        return rows
    except Exception as e:
        print(f"      SMOTE error: {e}")
        return []


OPENFE_SEED_TIMEOUT = 600  # seconds; pathological seeds cancelled past this


def run_openfe_baseline(X_tr, y_tr, X_te, y_te, task_type, seed, ts,
                        features_df_tr, features_df_te, target_raw_tr=None,
                        ds_name=''):
    """OpenFE wrapper with hard timeout + native output suppression.

    OpenFE invokes LightGBM, which on some high-dim / highly-correlated
    datasets enters a zero-feature retry loop and spams millions of
    `[LightGBM] [Warning]` lines at a rate of thousands per second. We run
    the real work in a daemon thread with a 5-minute timeout per seed so a
    pathological fit cannot hang the whole dataset run.
    """
    holder = {'rows': []}

    def _worker():
        try:
            holder['rows'] = _run_openfe_inner(
                X_tr, y_tr, X_te, y_te, task_type, seed, ts,
                features_df_tr, features_df_te, target_raw_tr, ds_name)
        except Exception as e:
            print(f"      OpenFE error: {e}")
            holder['rows'] = []

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=OPENFE_SEED_TIMEOUT)
    if t.is_alive():
        # Worker is stuck, possibly inside _SuppressNativeOutput. Force
        # restore fds before printing so the diagnostic actually reaches
        # the log file. Before giving up, give it a short grace period:
        # the timeout can fire mid-eval when fit+transform already succeeded.
        t.join(timeout=60)
        if t.is_alive():
            _SuppressNativeOutput.force_restore()
            print(f"      OpenFE timeout after {OPENFE_SEED_TIMEOUT+60}s (daemon left to die)")
            # Still return whatever the worker may have populated before
            return holder.get('rows', []) or []
    return holder['rows']


def _run_openfe_inner(X_tr, y_tr, X_te, y_te, task_type, seed, ts,
                      features_df_tr, features_df_te, target_raw_tr, ds_name):
    """Original OpenFE implementation, wrapped for timeout by run_openfe_baseline.

    NOTE: OpenFE 0.0.12 unconditionally uses ProcessPoolExecutor, which on Windows
    spawns child processes that fail with a bootstrapping RuntimeError when called
    from a script that doesn't run directly as __main__. We monkey-patch
    ProcessPoolExecutor -> ThreadPoolExecutor before calling fit to avoid subprocess
    spawn entirely.
    """
    _orig_ppe = None
    _orig_ppe_utils = None
    _orig_cal = None
    _orig_transform_fn = None
    try:
        import openfe.openfe as openfe_mod
        import openfe.utils as openfe_utils_mod
        from concurrent.futures import ThreadPoolExecutor
        # Save and patch BOTH openfe.py and utils.py (transform uses utils.ProcessPoolExecutor)
        _orig_ppe = openfe_mod.ProcessPoolExecutor
        _orig_ppe_utils = openfe_utils_mod.ProcessPoolExecutor
        openfe_mod.ProcessPoolExecutor = ThreadPoolExecutor
        openfe_utils_mod.ProcessPoolExecutor = ThreadPoolExecutor

        # Replace _cal and transform with fully-synchronous versions that
        # bypass ThreadPoolExecutor entirely. OpenFE's executor wrapping adds
        # no speedup at n_jobs=1 and has been observed to return None on edge
        # cases. Running sequentially is both simpler and more reliable.
        _orig_cal = openfe_utils_mod._cal
        def _cal_sync(feature, n_train):
            import pandas as _pd, numpy as _np
            from openfe.utils import tree_to_formula as _t2f
            try:
                base_features = ['openfe_index']
                base_features.extend(feature.get_fnode())
                _data = _pd.read_feather('./openfe_tmp_data.feather', columns=base_features).set_index('openfe_index')
                feature.calculate(_data, is_root=True)
                if (str(feature.data.dtype) == 'category') or (str(feature.data.dtype) == 'object'):
                    pass
                else:
                    feature.data = feature.data.replace([-_np.inf, _np.inf], _np.nan)
            except Exception as _ex:
                print(f"      [_cal err] {type(_ex).__name__}: {_ex}")
                return None
            return ((str(feature.data.dtype) == 'category') or (str(feature.data.dtype) == 'object')), \
                   feature.data.values.ravel()[:n_train], \
                   feature.data.values.ravel()[n_train:], \
                   _t2f(feature)
        openfe_utils_mod._cal = _cal_sync

        # Fully synchronous transform (no executor at all)
        _orig_transform_fn = openfe_utils_mod.transform
        def _sync_transform(X_train, X_test, new_features_list, n_jobs=1, name=""):
            import pandas as _pd, numpy as _np
            if len(new_features_list) == 0:
                return X_train, X_test
            data = _pd.concat([X_train, X_test], axis=0)
            data.index.name = 'openfe_index'
            data.reset_index().to_feather('./openfe_tmp_data.feather')
            n_train = len(X_train)
            results_out = []
            for feature in new_features_list:
                r = _cal_sync(feature, n_train)
                results_out.append(r)
            _train = []; _test = []; names = []; cat_feats = []
            for i, res in enumerate(results_out):
                if res is None:
                    continue
                is_cat, d1, d2, f = res
                col = 'autoFE_f_%d' % i + name
                names.append(col)
                _train.append(d1); _test.append(d2)
                if is_cat:
                    cat_feats.append(col)
            if not names:
                return X_train, X_test
            _train = _np.vstack(_train)
            _test = _np.vstack(_test)
            _train = _pd.DataFrame(_train.T, columns=names, index=X_train.index)
            _test = _pd.DataFrame(_test.T, columns=names, index=X_test.index)
            for c in _train.columns:
                if c in cat_feats:
                    _train[c] = _train[c].astype('category')
                    _test[c] = _test[c].astype('category')
                else:
                    _train[c] = _train[c].astype('float')
                    _test[c] = _test[c].astype('float')
            _train = _pd.concat([X_train, _train], axis=1)
            _test = _pd.concat([X_test, _test], axis=1)
            return _train, _test
        openfe_utils_mod.transform = _sync_transform

        from openfe import OpenFE, transform

        # Clean any stale temp files before each run
        for f in os.listdir(BASE):
            if f.startswith('openfe_tmp'):
                try:
                    os.remove(os.path.join(BASE, f))
                except OSError:
                    pass

        ofe = OpenFE()

        # Prepare numeric-only DataFrames for OpenFE
        train_df = features_df_tr.select_dtypes(include=[np.number]).copy().reset_index(drop=True)
        test_df = features_df_te.select_dtypes(include=[np.number]).copy().reset_index(drop=True)

        # For very large/high-dim datasets, subsample rows AND features for
        # OpenFE tractability. Paper notes OpenFE fails on ct_slice (D=385).
        # We fit on a subsample, then transform the subsampled feature set.
        _MAX_TRAIN_ROWS = 2000
        # Module-level overrides (None = defaults). Used by generate_openfe_npz retry logic.
        _MAX_FEATURES = globals().get('OPENFE_MAX_FEATURES_OVERRIDE') or 30
        _RAND_FEAT_SEED = globals().get('OPENFE_RANDOM_FEATURE_SUBSAMPLE_SEED')
        _target_raw_fit = target_raw_tr
        rng_ss = np.random.RandomState(seed)
        if train_df.shape[1] > _MAX_FEATURES:
            if _RAND_FEAT_SEED is not None:
                rng_feat = np.random.RandomState(_RAND_FEAT_SEED)
                top_feat = list(rng_feat.choice(train_df.columns, _MAX_FEATURES, replace=False))
                print(f"      [openfe] feature subsample: D {features_df_tr.shape[1]}->{len(top_feat)} (random_seed={_RAND_FEAT_SEED})", flush=True)
            else:
                variances = train_df.var().fillna(0)
                top_feat = variances.nlargest(_MAX_FEATURES).index.tolist()
                print(f"      [openfe] feature subsample: D {features_df_tr.shape[1]}->{len(top_feat)}", flush=True)
            train_df = train_df[top_feat].copy()
            test_df = test_df[top_feat].copy()
        if len(train_df) > _MAX_TRAIN_ROWS:
            sub_idx = rng_ss.choice(len(train_df), _MAX_TRAIN_ROWS, replace=False)
            train_df_fit = train_df.iloc[sub_idx].reset_index(drop=True)
            if target_raw_tr is not None:
                _tr_vals = (target_raw_tr.values if hasattr(target_raw_tr, 'values')
                            else np.asarray(target_raw_tr))
                _target_raw_fit = pd.Series(_tr_vals[sub_idx]).reset_index(drop=True)
            else:
                _target_raw_fit = pd.Series(np.asarray(y_tr)[sub_idx]).reset_index(drop=True)
            print(f"      [openfe] row subsample: N {len(features_df_tr)}->{_MAX_TRAIN_ROWS}", flush=True)
        else:
            train_df_fit = train_df

        # For classification with tiny classes, drop singletons before fit
        # (OpenFE does an internal stratified split that fails with <2/class)
        if task_type == 'classification' and _target_raw_fit is not None:
            tt = np.asarray(_target_raw_fit)
            uq, cnt = np.unique(tt, return_counts=True)
            if cnt.min() < 3:
                keep = set(uq[cnt >= 3].tolist())
                if len(keep) >= 2:
                    mask = np.isin(tt, list(keep))
                    train_df_fit = train_df_fit[mask].reset_index(drop=True)
                    _target_raw_fit = pd.Series(tt[mask]).reset_index(drop=True)
                    print(f"      [openfe] dropped tiny classes: {len(tt)}->{len(tt[mask])}", flush=True)

        # Sanitize column names — OpenFE parses names as formulas, so special
        # chars like parens/commas/spaces/hyphens break feature parsing
        # (iris 'petal length (cm)' was parsed as function call with arg 'cm').
        def _clean(c):
            s = str(c)
            for ch in ' -(),+*/[]{}':
                s = s.replace(ch, '_')
            # collapse repeated underscores
            while '__' in s:
                s = s.replace('__', '_')
            return s.strip('_') or f'col_{abs(hash(c)) % 10000}'
        safe_cols = {c: _clean(c) for c in train_df.columns}
        # Ensure uniqueness
        seen = {}
        final_cols = {}
        for orig, new in safe_cols.items():
            if new in seen:
                seen[new] += 1
                new = f'{new}_{seen[new]}'
            else:
                seen[new] = 0
            final_cols[orig] = new
        train_df = train_df.rename(columns=final_cols)
        test_df = test_df.rename(columns=final_cols)
        train_df_fit = train_df_fit.rename(columns=final_cols)

        # Label as DataFrame (OpenFE 0.0.12 + pandas 2.x compatibility)
        if _target_raw_fit is not None:
            label_vals = (_target_raw_fit.values if hasattr(_target_raw_fit, 'values')
                          else np.array(_target_raw_fit))
        else:
            label_vals = y_tr
        label_df = pd.DataFrame({'label': label_vals}, index=train_df_fit.index)

        # Adjust parameters based on dataset size and dimensionality
        n_feat = train_df_fit.shape[1]
        n_rows = len(train_df_fit)
        n_blocks = 8 if n_rows < 5000 else 16 if n_rows < 20000 else 32
        # For high-dimensional data, use more blocks to reduce memory
        if n_feat > 100:
            n_blocks = max(n_blocks, 32)

        # Use unique temp path per dataset/seed to avoid conflicts
        tmp_path = os.path.join(BASE, f'openfe_tmp_{ds_name}_{seed}')

        # OpenFE fit + transform under native-output suppression so LightGBM
        # warning spam cannot inflate the log file or saturate stdout.
        # For very small / low-dimensional datasets, OpenFE needs relaxed
        # candidate thresholds (iris D=4 cannot satisfy default min=10).
        min_cand = min(10, max(2, n_feat))
        # Use 'corr' stage1_metric for multiclass to avoid a list-vs-list
        # subtraction bug in OpenFE's delete_same() with LGBM scores.
        _n_unique_labels = int(pd.Series(label_vals).nunique()) if label_vals is not None else 2
        stage1_metric = 'corr' if (task_type == 'classification' and _n_unique_labels > 2) else 'predictive'
        # Suppress LightGBM output (it calls C-level stdout) during BOTH
        # fit and transform — even the sync transform triggers LightGBM via
        # internal feature.calculate() for some tree-based ops.
        with _SuppressNativeOutput():
            features = ofe.fit(data=train_df_fit, label=label_df,
                              n_jobs=1, verbose=False,
                              n_data_blocks=n_blocks,
                              min_candidate_features=min_cand,
                              stage1_metric=stage1_metric,
                              stage2_params={'n_estimators': 100},
                              tmp_save_path=tmp_path)

            n_feat_out = len(features) if features is not None else 'None'
            if features is None or len(features) == 0:
                print(f"      [openfe] features={n_feat_out}", flush=True)
                return []
            top_features = features[:min(10, len(features))]
            if len(top_features) == 0:
                return []

            # Synchronous transform via module. Use FULL train_df (not subsample).
            tx = openfe_utils_mod.transform(train_df, test_df, top_features, n_jobs=1)
        print(f"      [openfe] features={n_feat_out}", flush=True)
        if tx is None:
            return []
        train_new, test_new = tx

        # Extract only the NEW columns (not original ones)
        orig_cols = set(train_df.columns)
        new_cols = [c for c in train_new.columns if c not in orig_cols]
        print(f"      [openfe] new_cols={len(new_cols)} (tx shape: train={train_new.shape}, test={test_new.shape})", flush=True)
        if not new_cols:
            return []

        new_tr = train_new[new_cols].values.astype(float)
        new_te = test_new[new_cols].values.astype(float)

        # Handle NaN/Inf
        new_tr = np.nan_to_num(new_tr, nan=0.0, posinf=0.0, neginf=0.0)
        new_te = np.nan_to_num(new_te, nan=0.0, posinf=0.0, neginf=0.0)

        # Combined: Original preprocessed + OpenFE features
        X_tr_comb = np.hstack([X_tr, new_tr])
        X_te_comb = np.hstack([X_te, new_te])

        rows = eval_features(X_tr_comb, y_tr, X_te_comb, y_te, task_type, seed, ts)
        for r in rows:
            r['Method'] = 'OpenFE'
        return rows
    except Exception as e:
        import traceback as _tb
        tb_str = _tb.format_exc()
        print(f"      OpenFE error: {e}")
        print(f"      OpenFE tb (last frame): {tb_str.strip().splitlines()[-3] if tb_str else 'none'}")
        return []
    finally:
        # Restore ProcessPoolExecutor monkey-patches
        if _orig_ppe is not None:
            try:
                import openfe.openfe as openfe_mod
                openfe_mod.ProcessPoolExecutor = _orig_ppe
            except Exception:
                pass
        if _orig_ppe_utils is not None:
            try:
                import openfe.utils as openfe_utils_mod
                openfe_utils_mod.ProcessPoolExecutor = _orig_ppe_utils
            except Exception:
                pass
        if _orig_cal is not None:
            try:
                import openfe.utils as openfe_utils_mod
                openfe_utils_mod._cal = _orig_cal
            except Exception:
                pass
        if _orig_transform_fn is not None:
            try:
                import openfe.utils as openfe_utils_mod
                openfe_utils_mod.transform = _orig_transform_fn
            except Exception:
                pass


def run_featuretools_baseline(X_tr, y_tr, X_te, y_te, task_type, seed, ts,
                               features_df_tr, features_df_te):
    """FeatureTools: Deep feature synthesis."""
    try:
        import featuretools as ft

        # Create entity sets
        train_df = features_df_tr.copy().reset_index(drop=True)
        test_df = features_df_te.copy().reset_index(drop=True)
        # FeatureTools requires string column names (year_prediction has int cols)
        train_df.columns = [str(c) for c in train_df.columns]
        test_df.columns = [str(c) for c in test_df.columns]
        train_df['__id__'] = range(len(train_df))
        test_df['__id__'] = range(len(test_df))

        # Only use numeric columns for DFS
        num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c != '__id__']

        if len(num_cols) == 0:
            print("      FeatureTools: no numeric columns")
            return []

        # Build entity set with train data
        es_train = ft.EntitySet(id='train')
        es_train = es_train.add_dataframe(
            dataframe_name='data',
            dataframe=train_df[['__id__'] + num_cols],
            index='__id__')

        # Generate features
        feature_matrix_tr, feature_defs = ft.dfs(
            entityset=es_train,
            target_dataframe_name='data',
            trans_primitives=['add_numeric', 'multiply_numeric'],
            max_depth=1,
            max_features=20,
            verbose=False)

        # Apply to test
        es_test = ft.EntitySet(id='test')
        es_test = es_test.add_dataframe(
            dataframe_name='data',
            dataframe=test_df[['__id__'] + num_cols],
            index='__id__')

        feature_matrix_te = ft.calculate_feature_matrix(
            features=feature_defs,
            entityset=es_test,
            verbose=False)

        new_tr = feature_matrix_tr.select_dtypes(include=[np.number]).values
        new_te = feature_matrix_te.select_dtypes(include=[np.number]).values
        new_tr = np.nan_to_num(new_tr, nan=0.0, posinf=0.0, neginf=0.0)
        new_te = np.nan_to_num(new_te, nan=0.0, posinf=0.0, neginf=0.0)

        # Combined: Original + FT features
        X_tr_comb = np.hstack([X_tr, new_tr])
        X_te_comb = np.hstack([X_te, new_te])

        rows = eval_features(X_tr_comb, y_tr, X_te_comb, y_te, task_type, seed, ts)
        for r in rows:
            r['Method'] = 'FTools'
        return rows
    except Exception as e:
        print(f"      FTools error: {e}")
        return []


# ============================================================================
# Main Runner
# ============================================================================
def run_single_dataset(name, data, methods=['PCA', 'SMOTE', 'OpenFE', 'FTools']):
    """Run all baselines for a single dataset."""
    features, target, task_type = data['features'], data['target'], data['task_type']
    X, y, ts = preprocess(features, target, task_type)
    metric_name = "Accuracy" if task_type == 'classification' else "R2"

    print(f"\n{'='*60}")
    print(f"[Baseline] {name.upper()} | {task_type} | N={len(y)} D={X.shape[1]}")
    print(f"Methods: {methods}")
    print(f"{'='*60}")

    all_rows = []

    for si, seed in enumerate(SEEDS):
        print(f"\n  Seed {si+1}/{len(SEEDS)} ({seed})")
        t0 = time.time()

        np.random.seed(seed)
        stratify = y if task_type == 'classification' else None
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.3, random_state=seed, stratify=stratify)
            idx_tr, idx_te = train_test_split(
                np.arange(len(y)), test_size=0.3, random_state=seed, stratify=stratify)
        except ValueError:
            # Fallback to non-stratified if class too small
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.3, random_state=seed)
            idx_tr, idx_te = train_test_split(
                np.arange(len(y)), test_size=0.3, random_state=seed)
        feat_df_tr = features.iloc[idx_tr].reset_index(drop=True)
        feat_df_te = features.iloc[idx_te].reset_index(drop=True)

        # --- PCA ---
        if 'PCA' in methods:
            print(f"    PCA...", end=" ", flush=True)
            rows = run_pca_baseline(X_tr, y_tr, X_te, y_te, task_type, seed, ts)
            for r in rows:
                r['Dataset'] = name
            all_rows.extend(rows)
            print(f"done ({len(rows)} results)")

        # --- SMOTE (handles both classification and regression via binning) ---
        if 'SMOTE' in methods:
            print(f"    SMOTE...", end=" ", flush=True)
            rows = run_smote_baseline(X_tr, y_tr, X_te, y_te, task_type, seed, ts)
            for r in rows:
                r['Dataset'] = name
            all_rows.extend(rows)
            print(f"done ({len(rows)} results)")

        # --- OpenFE ---
        if 'OpenFE' in methods:
            print(f"    OpenFE...", end=" ", flush=True)
            target_raw_tr = target.iloc[idx_tr].reset_index(drop=True)
            rows = run_openfe_baseline(X_tr, y_tr, X_te, y_te, task_type, seed, ts,
                                       feat_df_tr, feat_df_te, target_raw_tr,
                                       ds_name=name)
            for r in rows:
                r['Dataset'] = name
            all_rows.extend(rows)
            print(f"done ({len(rows)} results)")
            gc.collect()

        # --- FeatureTools ---
        if 'FTools' in methods:
            print(f"    FTools...", end=" ", flush=True)
            rows = run_featuretools_baseline(X_tr, y_tr, X_te, y_te, task_type, seed, ts,
                                              feat_df_tr, feat_df_te)
            for r in rows:
                r['Dataset'] = name
            all_rows.extend(rows)
            print(f"done ({len(rows)} results)")
            gc.collect()

        elapsed = time.time() - t0
        print(f"  Seed {seed} total: {elapsed:.1f}s")

    df = pd.DataFrame(all_rows)
    return df


def main():
    parser = argparse.ArgumentParser(description="Baseline experiments for MPT defense")
    parser.add_argument('--dataset', type=str, default=None, help='Single dataset name')
    parser.add_argument('--method', type=str, default=None,
                        help='Single method: PCA, SMOTE, OpenFE, FTools')
    parser.add_argument('--skip-openfe', action='store_true', help='Skip OpenFE')
    parser.add_argument('--skip-ftools', action='store_true', help='Skip FeatureTools')
    args = parser.parse_args()

    methods = ['PCA', 'SMOTE', 'OpenFE', 'FTools']
    if args.method:
        methods = [args.method]
    if args.skip_openfe and 'OpenFE' in methods:
        methods.remove('OpenFE')
    if args.skip_ftools and 'FTools' in methods:
        methods.remove('FTools')

    print(f"MPT Baseline Experiments")
    print(f"Methods: {methods}")
    print(f"Seeds: {SEEDS}")

    datasets = load_all_datasets()
    target_ds = ALL_DATASETS if args.dataset is None else [args.dataset]

    print(f"\nLoaded {len(datasets)} datasets")
    print(f"Target: {len(target_ds)} datasets")
    for name in target_ds:
        if name in datasets:
            d = datasets[name]
            print(f"  {name:20s} | {d['task_type']:15s} | N={len(d['target']):>6d} D={d['features'].shape[1]:>3d}")
        else:
            print(f"  {name:20s} | NOT FOUND")

    # Check which are already done
    done_methods = {}
    for f in os.listdir(RESULTS_DIR):
        if f.endswith('_baseline.csv'):
            ds_name = f.replace('_baseline.csv', '')
            try:
                existing = pd.read_csv(os.path.join(RESULTS_DIR, f))
                done_methods[ds_name] = set(existing['Method'].unique())
            except:
                pass

    all_results = []

    for name in target_ds:
        if name not in datasets:
            print(f"\n[SKIP] {name}: not loaded")
            continue

        # Check what methods are already done
        already_done = done_methods.get(name, set())
        remaining_methods = [m for m in methods if m not in already_done]
        # SMOTE only for classification
        if datasets[name]['task_type'] != 'classification' and 'SMOTE' in remaining_methods:
            remaining_methods.remove('SMOTE')

        if not remaining_methods:
            print(f"\n[SKIP] {name}: all methods already done ({already_done})")
            existing = pd.read_csv(os.path.join(RESULTS_DIR, f'{name}_baseline.csv'))
            all_results.append(existing)
            continue

        try:
            raw = run_single_dataset(name, datasets[name], methods=remaining_methods)

            # Merge with existing results if any
            existing_path = os.path.join(RESULTS_DIR, f'{name}_baseline.csv')
            if os.path.exists(existing_path):
                existing = pd.read_csv(existing_path)
                raw = pd.concat([existing, raw], ignore_index=True)

            raw.to_csv(existing_path, index=False)
            all_results.append(raw)
            print(f"  Saved: {existing_path}")

        except Exception as e:
            print(f"\n[ERROR] {name}: {e}")
            import traceback; traceback.print_exc()

        gc.collect()

    # Combine all results
    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(os.path.join(RESULTS_DIR, 'all_baselines.csv'), index=False)

        # Summary
        print(f"\n{'='*70}")
        print("BASELINE SUMMARY")
        print(f"{'='*70}")

        for ds_name in sorted(combined['Dataset'].unique()):
            ds_df = combined[combined['Dataset'] == ds_name]
            metric_cols = [c for c in ds_df.columns if c in ['Accuracy', 'R2']]
            if not metric_cols:
                continue
            metric = metric_cols[0]
            print(f"\n{ds_name.upper()} ({metric}):")

            for method in sorted(ds_df['Method'].unique()):
                m_df = ds_df[ds_df['Method'] == method]
                for model in ['LR', 'RF', 'XGB']:
                    model_df = m_df[m_df['Model'] == model]
                    if len(model_df) > 0:
                        mean = model_df[metric].mean()
                        std = model_df[metric].std()
                        print(f"  {method:8s} + {model:4s}: {mean:.2f} +/- {std:.2f}")

        print(f"\nResults saved to: {RESULTS_DIR}/")
        print(f"Total: {combined['Dataset'].nunique()} datasets, "
              f"{combined['Method'].nunique()} methods")


if __name__ == "__main__":
    main()
