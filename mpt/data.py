"""
MPT Data Utilities

Contains:
  - FIXED_SEEDS      -- per-dataset reproducibility seeds
  - SimpleDataset    -- lightweight PyTorch Dataset wrapper
  - preprocess       -- numeric + categorical feature preprocessing
  - load_datasets    -- loads all supported benchmark datasets
"""

import os
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from sklearn.preprocessing import (
    LabelEncoder,
    PowerTransformer,
    StandardScaler,
)
from sklearn.datasets import (
    fetch_california_housing,
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
)
from scipy.stats import skew

warnings.filterwarnings("ignore")


# Per-dataset fixed seeds for reproducible 5-fold evaluation
FIXED_SEEDS: dict = {
    "wine": [229, 36, 8883, 4168, 5151],
    "iris": [7879, 9750, 3963, 4987, 1098],
    "breast_cancer": [5703, 8162, 6102, 9916, 5540],
    "german_credit": [6542, 3770, 5855, 4547, 5192],
    "churn": [1977, 2443, 8930, 3015, 9779],
    "adult": [9779, 3015, 8930, 2443, 1977],
    "credit_default": [9009, 3956, 8860, 4818, 4175],
    "diabetes": [2553, 7160, 1311, 5664, 2338],
    "insurance": [7543, 1638, 3758, 4304, 1320],
    "abalone": [9956, 9066, 2598, 9792, 2293],
    "california_housing": [6523, 3652, 9542, 4677, 3946],
}


class SimpleDataset(Dataset):
    """Minimal PyTorch Dataset wrapping numpy feature/target arrays.

    Args:
        features: (N, D) float array.
        targets: (N,) label or value array.
    """

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def preprocess(
    features_df: pd.DataFrame,
    target_series: pd.Series,
    task_type: str,
    cat_threshold: int = 20,
):
    """Preprocess features and targets for MPT training.

    Numeric columns with high skew are Yeo-Johnson transformed before
    standard scaling. Categorical columns are integer label-encoded.
    Regression targets are standard-scaled; a scaler is returned so
    predictions can be inverse-transformed for metric computation.

    Args:
        features_df: Raw feature DataFrame.
        target_series: Raw target Series.
        task_type: 'classification' or 'regression'.
        cat_threshold: Columns with fewer than this many unique values are
            treated as categorical.

    Returns:
        Tuple of (X: np.ndarray, y: np.ndarray, target_scaler or None).
    """
    fc = features_df.copy()
    num_cols = [
        c
        for c in fc.columns
        if fc[c].dtype != "object"
        and fc[c].dtype.name != "category"
        and fc[c].nunique() > cat_threshold
    ]
    cat_cols = [c for c in fc.columns if c not in num_cols]

    parts = []
    if cat_cols:
        for c in cat_cols:
            parts.append(
                LabelEncoder().fit_transform(fc[c].astype(str)).reshape(-1, 1)
            )
    if num_cols:
        transformed = []
        for c in num_cols:
            col_data = fc[[c]].dropna()
            if len(col_data) > 20 and abs(skew(col_data.values.flatten())) > 1.0:
                try:
                    transformed.append(
                        PowerTransformer(method="yeo-johnson").fit_transform(col_data)
                    )
                except Exception:
                    transformed.append(col_data.values)
            else:
                transformed.append(col_data.values)
        parts.insert(0, StandardScaler().fit_transform(np.hstack(transformed)))

    X = np.hstack(parts) if parts else np.empty((len(features_df), 0))

    target_scaler = None
    if task_type == "regression":
        target_scaler = StandardScaler()
        y = target_scaler.fit_transform(
            target_series.values.reshape(-1, 1)
        ).flatten()
    else:
        y = LabelEncoder().fit_transform(target_series.astype(str))

    return X, y, target_scaler


def load_datasets(data_dir: str = "data") -> dict:
    """Load all benchmark datasets.

    Scikit-learn built-in datasets are loaded directly. File-based datasets
    are expected under ``data_dir`` with the following layout::

        data/
          insurance/insurance.csv
          churn/churn.csv
          credit_default/default of credit card clients.csv
          adult/adult.data
          adult/adult.test

    UCI datasets (German Credit, Abalone) are fetched via ``ucimlrepo`` if
    that package is installed.

    Args:
        data_dir: Path to the directory containing file-based datasets.

    Returns:
        Dict mapping dataset name to a dict with keys:
          ``features`` (DataFrame), ``target`` (Series), ``task_type`` (str).
    """
    datasets = {}

    # ---- sklearn built-in datasets ----------------------------------------
    for name, loader in [
        ("wine", load_wine),
        ("iris", load_iris),
        ("breast_cancer", load_breast_cancer),
    ]:
        d = loader()
        datasets[name] = {
            "features": pd.DataFrame(d.data, columns=d.feature_names),
            "target": pd.Series(d.target),
            "task_type": "classification",
        }

    d = load_diabetes()
    datasets["diabetes"] = {
        "features": pd.DataFrame(d.data, columns=d.feature_names),
        "target": pd.Series(d.target),
        "task_type": "regression",
    }

    try:
        d = fetch_california_housing()
        datasets["california_housing"] = {
            "features": pd.DataFrame(d.data, columns=d.feature_names),
            "target": pd.Series(d.target),
            "task_type": "regression",
        }
    except Exception:
        pass

    # ---- CSV-based datasets -----------------------------------------------
    insurance_path = os.path.join(data_dir, "insurance", "insurance.csv")
    try:
        if os.path.exists(insurance_path):
            data = pd.read_csv(insurance_path)
            tc = next(
                (c for c in ["charges", "premium", "cost"] if c in data.columns), None
            )
            if tc:
                datasets["insurance"] = {
                    "features": data.drop(tc, axis=1),
                    "target": data[tc],
                    "task_type": "regression",
                }
    except Exception:
        pass

    churn_path = os.path.join(data_dir, "churn", "churn.csv")
    try:
        if os.path.exists(churn_path):
            data = pd.read_csv(churn_path)
            tc = next(
                (c for c in ["Churn", "churn", "Exited"] if c in data.columns), None
            )
            if tc:
                datasets["churn"] = {
                    "features": data.drop(tc, axis=1),
                    "target": data[tc],
                    "task_type": "classification",
                }
    except Exception:
        pass

    credit_path = os.path.join(
        data_dir, "credit_default", "default of credit card clients.csv"
    )
    try:
        if os.path.exists(credit_path):
            data = pd.read_csv(credit_path)
            datasets["credit_default"] = {
                "features": data.iloc[:, :-1],
                "target": data.iloc[:, -1],
                "task_type": "classification",
            }
    except Exception:
        pass

    # ---- Adult Income -------------------------------------------------------
    adult_train = os.path.join(data_dir, "adult", "adult.data")
    adult_test = os.path.join(data_dir, "adult", "adult.test")
    try:
        if os.path.exists(adult_train) and os.path.exists(adult_test):
            cols = [
                "age", "workclass", "fnlwgt", "education", "education-num",
                "marital-status", "occupation", "relationship", "race", "sex",
                "capital-gain", "capital-loss", "hours-per-week",
                "native-country", "income",
            ]
            tr = pd.read_csv(adult_train, header=None, na_values=" ?")
            tr.columns = cols
            te = pd.read_csv(adult_test, header=None, na_values=" ?", skiprows=1)
            te.columns = cols
            te["income"] = te["income"].str.rstrip(".")
            data = pd.concat([tr, te]).dropna().reset_index(drop=True)
            data["income"] = (data["income"] == " >50K").astype(int)
            datasets["adult"] = {
                "features": data.drop("income", axis=1),
                "target": data["income"],
                "task_type": "classification",
            }
    except Exception:
        pass

    # ---- UCI datasets via ucimlrepo (optional) ------------------------------
    try:
        from ucimlrepo import fetch_ucirepo

        g = fetch_ucirepo(id=144)
        f = g.data.features
        t = (
            g.data.targets.iloc[:, 0]
            if isinstance(g.data.targets, pd.DataFrame)
            else g.data.targets
        )
        if set(sorted(t.unique())) == {1, 2}:
            t = (t == 1).astype(int)
        datasets["german_credit"] = {
            "features": f,
            "target": t,
            "task_type": "classification",
        }
    except Exception:
        pass

    try:
        from ucimlrepo import fetch_ucirepo

        ab = fetch_ucirepo(id=1)
        f = ab.data.features
        t = (
            ab.data.targets.iloc[:, 0]
            if isinstance(ab.data.targets, pd.DataFrame)
            else ab.data.targets
        )
        c = pd.concat([f, t.to_frame("rings")], axis=1).dropna()
        datasets["abalone"] = {
            "features": c.iloc[:, :-1],
            "target": c.iloc[:, -1],
            "task_type": "regression",
        }
    except Exception:
        pass

    print(f"Loaded {len(datasets)} datasets")
    return datasets
