# Tuned Classical Baselines

This folder contains the runner for Optuna-tuned PCA, SMOTE, OpenFE, and FeatureTools baselines.

## Installation

```bash
pip install -r requirements.txt
```

Recommended Python version: 3.9-3.11.

## Data

Data files are not bundled in this anonymous package.

The runner first looks for:

```text
tuned_baselines_package/datasets_48.pkl
```

If that pickle is absent, it falls back to file-based datasets under:

```text
tuned_baselines_package/dataset/
  AD/adult.data
  AD/adult.test
  IN/insurance.csv
  CH/churn.csv
  DC/default of credit card clients.csv
```

Built-in scikit-learn datasets are loaded automatically.

## Usage

```bash
python run_tuned_baselines.py
python run_tuned_baselines.py --dataset wine
python run_tuned_baselines.py --skip-slow
python run_tuned_baselines.py --methods PCA,OpenFE
```

Outputs are written to `tuned_baselines_package/results/`.

This runner is intended for full baseline reproduction and can be slow. Use the root-level `smoke_test.py` for a fast repository check.
