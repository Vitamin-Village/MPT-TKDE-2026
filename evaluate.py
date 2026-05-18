"""
evaluate.py — Downstream evaluation of MPT-generated features.

Trains LR / DT / RF / XGB classifiers or regressors on three feature sets:
  - Original: the preprocessed input features
  - Generated: the MPT-generated features
  - Combined: original + generated concatenated

Reports mean +/- std over 5 fixed seeds for each dataset.

Usage
-----
Evaluate all available datasets:

    python evaluate.py

Evaluate specific datasets:

    python evaluate.py --datasets wine iris

Override epochs and number of seeds:

    python evaluate.py --epochs 100 --data-dir ./data --results-dir ./results
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

try:
    import xgboost as xgb
    XGB = True
except ImportError:
    XGB = False

from mpt.data import FIXED_SEEDS, load_datasets, preprocess
from mpt.loss import MultiPerspectiveLoss
from mpt.model import MPT
from mpt.data import SimpleDataset

warnings.filterwarnings("ignore")


def get_downstream_models(task_type: str, seed: int) -> dict:
    """Return a dict of downstream models for the given task type.

    Args:
        task_type: 'classification' or 'regression'.
        seed: Random seed for reproducibility.

    Returns:
        Dict mapping model name to fitted-ready sklearn estimator.
    """
    if task_type == "classification":
        models = {
            "LR": LogisticRegression(max_iter=1000, random_state=seed),
            "DT": DecisionTreeClassifier(random_state=seed),
            "RF": RandomForestClassifier(random_state=seed),
        }
        if XGB:
            models["XGB"] = xgb.XGBClassifier(
                random_state=seed,
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
            )
    else:
        models = {
            "LR": LinearRegression(),
            "DT": DecisionTreeRegressor(random_state=seed),
            "RF": RandomForestRegressor(random_state=seed),
        }
        if XGB:
            models["XGB"] = xgb.XGBRegressor(random_state=seed, verbosity=0)
    return models


def evaluate_features(
    X_tr, y_tr, X_te, y_te, nf_tr, nf_te, task_type, seed, target_scaler=None
) -> pd.DataFrame:
    """Evaluate downstream models on Original / Generated / Combined feature sets.

    Args:
        X_tr, y_tr: Training features and labels.
        X_te, y_te: Test features and labels.
        nf_tr, nf_te: MPT-generated features (train / test).
        task_type: 'classification' or 'regression'.
        seed: Random seed used for downstream models.
        target_scaler: StandardScaler used on regression targets (or None).

    Returns:
        DataFrame with columns [Feature_Set, Model, Metric, Score, Seed].
    """
    feature_sets = {
        "Original": (X_tr, X_te),
        "Generated": (nf_tr, nf_te),
        "Combined": (np.hstack([X_tr, nf_tr]), np.hstack([X_te, nf_te])),
    }
    metric_name = "Accuracy" if task_type == "classification" else "R2"
    rows = []

    for fs_name, (xtr, xte) in feature_sets.items():
        if xtr.shape[1] == 0:
            continue
        for model_name, model in get_downstream_models(task_type, seed).items():
            try:
                model.fit(xtr, y_tr)
                preds = model.predict(xte)
                if task_type == "regression" and target_scaler is not None:
                    y_true = target_scaler.inverse_transform(
                        y_te.reshape(-1, 1)
                    ).flatten()
                    y_pred = target_scaler.inverse_transform(
                        preds.reshape(-1, 1)
                    ).flatten()
                else:
                    y_true, y_pred = y_te, preds

                score = (
                    accuracy_score(y_true, y_pred) * 100
                    if task_type == "classification"
                    else r2_score(y_true, y_pred) * 100
                )
                rows.append(
                    {
                        "Feature_Set": fs_name,
                        "Model": model_name,
                        metric_name: score,
                        "Seed": seed,
                    }
                )
            except Exception:
                pass

    return pd.DataFrame(rows)


def run_evaluation(name: str, data: dict, device: torch.device, epochs: int = 150):
    """Train MPT and evaluate downstream performance over 5 seeds.

    Args:
        name: Dataset name.
        data: Dict with 'features', 'target', 'task_type'.
        device: Torch device.
        epochs: MPT training epochs per seed.

    Returns:
        Tuple of (summary DataFrame, raw results DataFrame).
    """
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    features, target, task_type = data["features"], data["target"], data["task_type"]
    X, y, target_scaler = preprocess(features, target, task_type)
    seeds = FIXED_SEEDS.get(name, [42, 123, 456, 789, 1024])

    n_features = X.shape[1]
    n_classes = len(np.unique(y)) if task_type == "classification" else 1
    G = min(4, max(n_features, 2))

    print(f"\n{'='*60}")
    print(f"[MPT Eval] {name.upper()} | {task_type} | N={len(y)} D={n_features} G={G}")
    print(f"{'='*60}")

    all_res = []
    for si, seed in enumerate(seeds):
        print(f"  Seed {si+1}/{len(seeds)} ({seed})", end=" ... ", flush=True)

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        stratify = y if task_type == "classification" else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=stratify
        )

        model = MPT(n_features, n_classes, task_type, max_groups=G, embed_dim=64).to(device)
        criterion = MultiPerspectiveLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        use_amp = device.type == "cuda"
        amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        bs = 256 if len(y_tr) < 1000 else 512 if len(y_tr) < 10_000 else 1024
        loader = DataLoader(
            SimpleDataset(X_tr, y_tr), batch_size=bs, shuffle=True, pin_memory=True
        )

        for _epoch in tqdm(range(epochs), desc="Training", leave=False):
            model.train()
            for feats, tgts in loader:
                feats, tgts = feats.to(device), tgts.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(feats, training=True)
                    loss, _ = criterion(out, tgts, task_type)
                if torch.isnan(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                amp_scaler.step(optimizer)
                amp_scaler.update()
            scheduler.step()

        nf_tr, _ = model.generate_features(X_tr, bs, device)
        nf_te, _ = model.generate_features(X_te, bs, device)

        active = np.var(nf_tr, axis=0) > 1e-6
        nf_tr_f, nf_te_f = nf_tr[:, active], nf_te[:, active]

        res = evaluate_features(
            X_tr, y_tr, X_te, y_te, nf_tr_f, nf_te_f, task_type, seed, target_scaler
        )
        all_res.append(res)
        print(f"done | active={active.sum()}/{G}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.concat(all_res, ignore_index=True)
    metric_name = "Accuracy" if task_type == "classification" else "R2"
    grouped = df.groupby(["Feature_Set", "Model"])[metric_name].agg(["mean", "std"])
    grouped["fmt"] = grouped.apply(
        lambda r: f"{r['mean']:.2f}+/-{r['std']:.2f}", axis=1
    )

    print(f"\n  Results ({metric_name}):")
    for (fs, mn), row in grouped.iterrows():
        print(f"    {fs:12s} | {mn:8s} | {row['fmt']}")

    return grouped, df


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MPT-generated features with downstream models"
    )
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Dataset names to evaluate (default: all available)")
    parser.add_argument("--epochs", type=int, default=150,
                        help="MPT training epochs per seed (default: 150)")
    parser.add_argument("--data-dir", default="data",
                        help="Directory containing file-based datasets (default: data/)")
    parser.add_argument("--results-dir", default="results",
                        help="Directory to save CSV results (default: results/)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"MPT Evaluation | Device: {device}")

    all_datasets = load_datasets(data_dir=args.data_dir)

    if args.datasets:
        all_datasets = {k: v for k, v in all_datasets.items() if k in args.datasets}
        missing = set(args.datasets) - set(all_datasets)
        if missing:
            print(f"Warning: datasets not found: {missing}")

    os.makedirs(args.results_dir, exist_ok=True)

    all_summaries = {}
    for name, data in all_datasets.items():
        try:
            summary, raw = run_evaluation(name, data, device, epochs=args.epochs)
            all_summaries[name] = summary
            raw.to_csv(
                os.path.join(args.results_dir, f"{name}_raw.csv"), index=False
            )
        except Exception as e:
            import traceback
            print(f"\nERROR on {name}: {e}")
            traceback.print_exc()

    # Final summary table
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    summary_rows = []
    for name, summary in all_summaries.items():
        task = all_datasets[name]["task_type"]
        metric_name = "Accuracy" if task == "classification" else "R2"
        print(f"\n{name.upper()} ({metric_name}):")
        for (fs, mn), row in summary.iterrows():
            print(f"  {fs:12s} | {mn:8s} | {row['fmt']}")
            summary_rows.append(
                {
                    "Dataset": name,
                    "Feature_Set": fs,
                    "Model": mn,
                    "Mean": row["mean"],
                    "Std": row["std"],
                    "Formatted": row["fmt"],
                }
            )

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(args.results_dir, "full_summary.csv"), index=False
        )
        print(f"\nResults saved to {args.results_dir}/")


if __name__ == "__main__":
    main()
