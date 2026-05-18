# MPT-TKDE-2026

Anonymous code package for **Diversity-Regularized Multi-Perspective Transformers for Traceable Tabular Feature Generation**, submitted to IEEE Transactions on Knowledge and Data Engineering.

This repository contains the canonical MPT implementation and the experiment runners used for the paper. Author and institution metadata are intentionally omitted for double-anonymous review. The `mpt/` package is a compact API mirror of the canonical implementation in `paper_mpt/run_all.py`; `smoke_test.py` verifies that the two remain compatible.

## Repository Contents

```text
mpt/                         # public MPT package API
paper_mpt/run_all.py          # canonical paper MPT experiment runner
run_mpt_tuned.py              # MPT + tuned downstream model runner
run_baselines_28.py           # PCA / SMOTE / OpenFE / FeatureTools baseline runner
run_difer.py                  # DIFER baseline runner
run_caafe.py                  # CAAFE local-LLM baseline runner
run_difer_tuned.py            # DIFER + tuned downstream model runner
run_caafe_tuned.py            # CAAFE + tuned downstream model runner
tuned_baselines_package/      # tuned classical-baseline runner
DIFER/autolearn/              # vendored DIFER source needed by run_difer.py
smoke_test.py                 # fast integration check
requirements.txt              # core MPT dependencies
LICENSE                       # MIT license for this anonymous package
```

Generated logs, cached bytecode, local result files, private paths, and large raw-data bundles are excluded.

## Installation

```bash
git clone https://github.com/anonymous-author/MPT-TKDE-2026.git
cd MPT-TKDE-2026
pip install -r requirements.txt
```

Python 3.9+ and PyTorch 2.0+ are recommended. CUDA is used automatically when available.

Optional packages for the full baseline suite:

```bash
pip install lightgbm catboost optuna imbalanced-learn openfe featuretools ucimlrepo openai
```

CAAFE experiments require a local OpenAI-compatible LLM endpoint. The supplied runner is standalone and configured through `OLLAMA_BASE_URL` and `OLLAMA_MODEL` in `run_caafe.py`.

## Quick Check

Use this command first. It verifies package imports, MPT forward/loss computation, canonical runner compatibility, and main runner imports. It does not reproduce the paper-scale experiment.

```bash
python smoke_test.py
```

Optional one-dataset runtime checks:

```bash
python train.py --datasets wine --epochs 1
python evaluate.py --datasets wine --epochs 1
python run_baselines_28.py --dataset wine --method PCA --skip-openfe
```

These commands are meant only to confirm that the repository runs in the local environment.

## Dataset Setup

Several small scikit-learn datasets are loaded automatically. File-based datasets are not bundled and must be placed in the paths expected by each runner.

For `train.py`, `evaluate.py`, and compact `mpt/` API examples, use:

```text
data/
  insurance/insurance.csv
  churn/churn.csv
  credit_default/default of credit card clients.csv
  adult/adult.data
  adult/adult.test
```

For `paper_mpt/run_all.py`, use:

```text
dataset/
  AD/adult.data
  AD/adult.test
  CH/churn.csv
  DC/default of credit card clients.csv
  IN/insurance.csv
  YE/YearPredictionMSD.txt

new_dataset/
  openml/<dataset>.csv
  openml/<dataset>.parquet
```

For `run_baselines_28.py`, `run_mpt_tuned.py`, `run_difer.py`, and the tuned full-experiment runners, use:

```text
new_dataset/
  AD/adult.data
  AD/adult.test
  CH/churn.csv
  DC/default of credit card clients.csv
  IN/insurance.csv
  CT/slice_localization_data.csv
  SC/skillcraft.csv
  YE/YearPredictionMSD.txt
  openml/<dataset>.csv
```

For `tuned_baselines_package/run_tuned_baselines.py`, either provide `tuned_baselines_package/datasets_48.pkl` or place file-based datasets under `tuned_baselines_package/dataset/`.

The exact dataset names and fallback download logic are documented in the corresponding runner scripts. If a file-based dataset is absent, the runner reports it as skipped rather than silently substituting another dataset.

## Full Reproduction Commands

Full paper-scale reproduction uses 48 datasets, 5 fixed seeds, and multiple downstream learners. These commands can take many hours or days depending on hardware and installed optional dependencies. Unlike `train.py` and `evaluate.py`, several full runners intentionally launch the full protocol and do not expose a one-dataset epoch shortcut.

```bash
# Canonical MPT experiment runner
python paper_mpt/run_all.py

# MPT with tuned downstream models
python run_mpt_tuned.py

# Classical automated feature-engineering baselines
python run_baselines_28.py

# DIFER baselines
python run_difer.py
python run_difer_tuned.py

# CAAFE baselines with a local LLM endpoint
python run_caafe.py
python run_caafe_tuned.py
```

For quick local verification, use the commands in **Quick Check** instead of launching full reproduction.

## Programmatic Usage

```python
import torch
from mpt import MPT, MultiPerspectiveLoss

model = MPT(n_features=5, n_classes=3, task_type="classification")
x = torch.randn(8, 5)
y = torch.randint(0, 3, (8,))
out = model(x, training=True)
loss, parts = MultiPerspectiveLoss()(out, y, "classification")
generated_columns = out["new_features"]
```

## Citation

```bibtex
@article{anonymous2026mpt,
  title   = {Diversity-Regularized Multi-Perspective Transformers for Traceable Tabular Feature Generation},
  author  = {Anonymous},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  year    = {2026},
  note    = {Under review}
}
```

## License

This anonymous code package is released under the MIT License. Vendored third-party baseline code remains under its original license where applicable.
