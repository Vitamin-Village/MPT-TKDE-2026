"""
train.py — MPT training script.

Usage
-----
Train on all available datasets (default 150 epochs):

    python train.py

Train on specific datasets:

    python train.py --datasets wine iris breast_cancer

Override epochs and data directory:

    python train.py --epochs 100 --data-dir ./data --results-dir ./results
"""

import argparse
import os
import time
import warnings

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from mpt.data import FIXED_SEEDS, SimpleDataset, load_datasets, preprocess
from mpt.loss import MultiPerspectiveLoss
from mpt.model import MPT

warnings.filterwarnings("ignore")


def train_dataset(name: str, data: dict, device: torch.device, epochs: int = 150):
    """Train MPT on a single dataset with 5 fixed seeds and return results.

    Args:
        name: Dataset name (used to look up fixed seeds).
        data: Dict with keys 'features', 'target', 'task_type'.
        device: Torch device to train on.
        epochs: Number of training epochs per seed.

    Returns:
        Tuple of (summary DataFrame, raw results DataFrame).
    """
    import pandas as pd
    from sklearn.metrics import accuracy_score, r2_score

    features, target, task_type = data["features"], data["target"], data["task_type"]
    X, y, target_scaler = preprocess(features, target, task_type)
    seeds = FIXED_SEEDS.get(name, [42, 123, 456, 789, 1024])

    n_features = X.shape[1]
    n_classes = len(np.unique(y)) if task_type == "classification" else 1
    G = min(4, max(n_features, 2))

    print(f"\n{'='*60}")
    print(f"[MPT] {name.upper()} | {task_type} | N={len(y)} D={n_features} G={G}")
    print(f"{'='*60}")

    all_res = []
    for si, seed in enumerate(seeds):
        print(f"  Seed {si+1}/{len(seeds)} ({seed})", end=" ... ", flush=True)
        t0 = time.time()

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
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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
                    warnings.warn(f"NaN loss at epoch {_epoch}; skipping batch.")
                    optimizer.zero_grad(set_to_none=True)
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

        # Feature generation
        nf_tr, masks_tr = model.generate_features(X_tr, bs, device)
        nf_te, _ = model.generate_features(X_te, bs, device)

        # Drop inactive dimensions
        active = np.var(nf_tr, axis=0) > 1e-6
        nf_tr_f, nf_te_f = nf_tr[:, active], nf_te[:, active]

        elapsed = time.time() - t0
        print(f"done ({elapsed:.1f}s) active={active.sum()}/{G}")

        # Store split data for evaluation
        all_res.append({
            "seed": seed,
            "X_tr": X_tr, "X_te": X_te,
            "y_tr": y_tr, "y_te": y_te,
            "nf_tr": nf_tr_f, "nf_te": nf_te_f,
            "target_scaler": target_scaler,
        })

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_res


def main():
    parser = argparse.ArgumentParser(description="Train MPT on tabular datasets")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Dataset names to run (default: all available)")
    parser.add_argument("--epochs", type=int, default=150,
                        help="Training epochs per seed (default: 150)")
    parser.add_argument("--data-dir", default="data",
                        help="Directory containing file-based datasets (default: data/)")
    parser.add_argument("--results-dir", default="results",
                        help="Directory to save CSV results (default: results/)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"MPT Training | Device: {device}")

    all_datasets = load_datasets(data_dir=args.data_dir)

    if args.datasets:
        all_datasets = {k: v for k, v in all_datasets.items() if k in args.datasets}
        missing = set(args.datasets) - set(all_datasets)
        if missing:
            print(f"Warning: datasets not found: {missing}")

    os.makedirs(args.results_dir, exist_ok=True)

    for name, data in all_datasets.items():
        try:
            results = train_dataset(name, data, device, epochs=args.epochs)
            # Save feature arrays from last seed as an example
            last = results[-1]
            import pandas as pd
            pd.DataFrame(last["nf_tr"]).to_csv(
                os.path.join(args.results_dir, f"{name}_generated_train.csv"),
                index=False,
            )
            pd.DataFrame(last["nf_te"]).to_csv(
                os.path.join(args.results_dir, f"{name}_generated_test.csv"),
                index=False,
            )
            print(f"  Saved generated features for '{name}' to {args.results_dir}/")
        except Exception as e:
            import traceback
            print(f"\nERROR on {name}: {e}")
            traceback.print_exc()

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
