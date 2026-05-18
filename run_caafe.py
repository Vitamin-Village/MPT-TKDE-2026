"""
CAAFE experiment using Ollama (qwen2.5:14b) as a local LLM backend.
Datasets: wine, iris, breast_cancer, heart_disease, sonar
Protocol: 5 seeds, 70/30 split, LR/DT/RF/XGB downstream evaluation
"""

import sys
import os
import copy
import ast
import warnings
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine, load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, label_binarize
import xgboost as xgb
import openai

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Ollama OpenAI-compatible client
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "qwen2.5:14b"
OLLAMA_API_KEY = "ollama"  # required by openai client but not validated by Ollama

client = openai.OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)


# ---------------------------------------------------------------------------
# Safe code execution (from CAAFE run_llm_code.py)
# ---------------------------------------------------------------------------
def check_ast(node: ast.AST) -> None:
    allowed_nodes = {
        ast.Module, ast.Expr, ast.Load, ast.BinOp, ast.UnaryOp, ast.Add,
        ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.USub, ast.UAdd, ast.Num, ast.Str, ast.Bytes, ast.List, ast.Tuple,
        ast.Dict, ast.Name, ast.Call, ast.Attribute, ast.keyword,
        ast.Subscript, ast.Index, ast.Slice, ast.Assign, ast.AugAssign,
        ast.NameConstant, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
        ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn, ast.And,
        ast.Or, ast.BitOr, ast.BitAnd, ast.BitXor, ast.Invert, ast.Not,
        ast.Constant, ast.Store, ast.If, ast.IfExp, ast.For, ast.While,
        ast.Break, ast.Continue, ast.Pass, ast.Assert, ast.Return,
        ast.FunctionDef, ast.ListComp, ast.SetComp, ast.DictComp,
        ast.GeneratorExp, ast.Await, ast.Yield, ast.YieldFrom, ast.Lambda,
        ast.BoolOp, ast.FormattedValue, ast.JoinedStr, ast.Set, ast.Ellipsis,
        ast.expr, ast.stmt, ast.expr_context, ast.boolop, ast.operator,
        ast.unaryop, ast.cmpop, ast.comprehension, ast.arguments, ast.arg,
        ast.Import, ast.ImportFrom, ast.alias,
    }
    allowed_packages = {"numpy", "pandas", "sklearn"}
    allowed_funcs = {
        "sum", "min", "max", "abs", "round", "len", "str", "int", "float",
        "bool", "list", "dict", "set", "tuple", "enumerate", "zip", "range",
        "sorted", "reversed",
    }
    allowed_attrs = {
        "array", "arange", "values", "linspace", "mean", "sum", "contains",
        "where", "min", "max", "median", "std", "sqrt", "pow", "iloc", "cut",
        "qcut", "inf", "nan", "isna", "map", "reshape", "shape", "split",
        "var", "codes", "abs", "cumsum", "cumprod", "cummax", "cummin",
        "diff", "repeat", "index", "log", "log10", "log1p", "slice", "exp",
        "expm1", "pct_change", "corr", "cov", "round", "clip", "dot",
        "transpose", "T", "astype", "copy", "drop", "dropna", "fillna",
        "replace", "merge", "append", "join", "groupby", "resample",
        "rolling", "expanding", "ewm", "agg", "aggregate", "filter",
        "transform", "apply", "pivot", "melt", "sort_values", "sort_index",
        "reset_index", "set_index", "reindex", "shift", "extract", "rename",
        "tail", "head", "describe", "count", "value_counts", "unique",
        "nunique", "idxmin", "idxmax", "isin", "between", "duplicated",
        "rank", "to_numpy", "to_dict", "to_list", "to_frame", "squeeze",
        "add", "sub", "mul", "div", "mod", "columns", "loc", "lt", "le",
        "eq", "ne", "ge", "gt", "all", "any", "conj", "conjugate", "trace",
        "prod", "flatten", "ravel", "swapaxes", "item", "tolist", "argmax",
        "argmin", "argsort", "nonzero", "ptp", "sort", "str", "dt", "cat",
        "sparse", "plot", "inplace",
    }
    if type(node) not in allowed_nodes:
        raise ValueError(f"Disallowed code: {ast.unparse(node)} is {type(node)}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id not in allowed_funcs:
            raise ValueError(f"Disallowed function: {node.func.id}")
    if isinstance(node, ast.Attribute) and node.attr not in allowed_attrs:
        raise ValueError(f"Disallowed attribute: {node.attr}")
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            if alias.name.split(".")[0] not in allowed_packages:
                raise ValueError(f"Disallowed package import: {alias.name}")
    for child in ast.iter_child_nodes(node):
        check_ast(child)


def run_llm_code(code: str, df: pd.DataFrame) -> pd.DataFrame:
    if not code or not code.strip():
        return copy.deepcopy(df)
    df = copy.deepcopy(df)
    access_scope = {"df": df, "pd": pd, "np": np}
    parsed = ast.parse(code)
    check_ast(parsed)
    exec(compile(parsed, filename="<ast>", mode="exec"), access_scope)
    return df


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------
def make_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "category":
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
    return df


def compute_auc(y_true, y_proba, classes):
    if len(classes) == 2:
        return roc_auc_score(y_true, y_proba[:, 1])
    else:
        y_bin = label_binarize(y_true, classes=classes)
        return roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")


# ---------------------------------------------------------------------------
# CAAFE prompt builder
# ---------------------------------------------------------------------------
def build_prompt(df: pd.DataFrame, dataset_description: str, target_col: str) -> str:
    samples = ""
    df_ = df.head(10)
    for col in df_.columns:
        nan_freq = "%.2g" % (df[col].isna().mean() * 100)
        s = df_[col].tolist()
        if str(df[col].dtype) == "float64":
            s = [round(v, 2) for v in s if isinstance(v, float)]
        samples += f"{col} ({df[col].dtype}): NaN-freq [{nan_freq}%], Samples {s}\n"

    return f"""
The dataframe `df` is loaded and in memory. Columns are also named attributes.
Description of the dataset in `df` (column dtypes might be inaccurate):
"{dataset_description}"

Columns in `df` (true feature dtypes listed here, categoricals encoded as int):
{samples}

This code was written by an expert datascientist working to improve predictions. It is a snippet of code that adds new columns to the dataset.
Number of samples (rows) in training dataset: {len(df)}

This code generates additional columns that are useful for a downstream classification algorithm (such as XGBoost) predicting "{target_col}".
Additional columns add new semantic information, that is they use real world knowledge on the dataset. They can e.g. be feature combinations, transformations, aggregations where the new column is a function of the existing columns.
The scale of columns and offset does not matter. Make sure all used columns exist. Follow the above description of columns closely and consider the datatypes and meanings of classes.
This code also drops columns, if these may be redundant and hurt the predictive performance of the downstream classifier (Feature selection). Dropping columns may help as the chance of overfitting is lower, especially if the dataset is small.
The classifier will be trained on the dataset with the generated columns and evaluated on a holdout set. The evaluation metric is accuracy. The best performing code will be selected.
Added columns can be used in other codeblocks, dropped columns are not available anymore.

Code formatting for each added column:
```python
# (Feature name and description)
# Usefulness: (Description why this adds useful real world knowledge)
# Input samples: (Three samples of the columns used)
(Some pandas code using df columns to add a new column for each row in df)
```end

Code formatting for dropping columns:
```python
# Explanation why the column XX is dropped
df.drop(columns=['XX'], inplace=True)
```end

Each codeblock generates up to 5 useful columns and can drop unused columns.
Each codeblock ends with ```end and starts with "```python"
Only use: numpy (np), pandas (pd). No other imports.
Codeblock:
"""


# ---------------------------------------------------------------------------
# CAAFE feature generation with Ollama
# ---------------------------------------------------------------------------
def generate_features_ollama(
    df_train: pd.DataFrame,
    dataset_description: str,
    target_col: str,
    iterations: int = 2,
    n_splits: int = 5,
) -> str:
    from sklearn.model_selection import cross_val_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    prompt = build_prompt(df_train, dataset_description, target_col)
    messages = [
        {
            "role": "system",
            "content": "You are an expert datascientist assistant. You answer only by generating Python code. Answer as concisely as possible.",
        },
        {"role": "user", "content": prompt},
    ]

    full_code = ""

    for i in range(iterations):
        print(f"  CAAFE iteration {i+1}/{iterations}...", flush=True)
        try:
            response = client.chat.completions.create(
                model=OLLAMA_MODEL,
                messages=messages,
                stop=["```end"],
                temperature=0.5,
                max_tokens=600,
            )
            code = response.choices[0].message.content
            code = code.replace("```python", "").replace("```", "").replace("<end>", "").strip()
        except Exception as e:
            print(f"  LLM call failed: {e}", flush=True)
            break

        if not code:
            print("  Empty code returned.", flush=True)
            break

        # Evaluate whether this code improves cross-val accuracy
        try:
            df_feat = df_train.drop(columns=[target_col])
            y = df_train[target_col].values

            df_base_num = make_numeric(df_feat)
            df_ext = run_llm_code(code, df_feat)
            df_ext_num = make_numeric(df_ext)

            pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, random_state=0))

            scores_base = cross_val_score(pipe, df_base_num.values, y, cv=n_splits, scoring="accuracy")
            scores_ext = cross_val_score(pipe, df_ext_num.values, y, cv=n_splits, scoring="accuracy")

            improvement = np.mean(scores_ext) - np.mean(scores_base)
            print(f"  Base acc: {np.mean(scores_base):.4f}, Extended acc: {np.mean(scores_ext):.4f}, Improvement: {improvement:+.4f}", flush=True)

            if improvement > 0:
                full_code += "\n" + code
                print("  Code kept.", flush=True)
                # Update df_train for next iteration
                df_train = run_llm_code(code, df_train)
            else:
                print("  Code discarded (no improvement).", flush=True)

            messages += [
                {"role": "assistant", "content": code},
                {
                    "role": "user",
                    "content": f"Performance after adding features ACC {np.mean(scores_ext):.3f}. {'Code was kept.' if improvement > 0 else 'Code was discarded.'}\nNext codeblock:\n",
                },
            ]
        except Exception as e:
            print(f"  Code execution/eval failed: {e}", flush=True)
            messages += [
                {"role": "assistant", "content": code},
                {
                    "role": "user",
                    "content": f"Code execution failed with error: {type(e).__name__}: {e}. Generate next feature (fixing error?):\n```python\n",
                },
            ]

    return full_code.strip()


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------
def load_datasets():
    datasets = {}

    # Wine
    d = load_wine()
    df = pd.DataFrame(d.data, columns=d.feature_names)
    df["target"] = d.target
    datasets["wine"] = {
        "df": df,
        "target": "target",
        "description": "Wine recognition dataset. Features are chemical measurements of wines from three different cultivars in Italy. Predict the wine cultivar (0, 1, or 2).",
    }

    # Iris
    d = load_iris()
    df = pd.DataFrame(d.data, columns=d.feature_names)
    df["target"] = d.target
    datasets["iris"] = {
        "df": df,
        "target": "target",
        "description": "Iris flower dataset. Features are sepal length, sepal width, petal length, petal width in cm. Predict the iris species (0=setosa, 1=versicolor, 2=virginica).",
    }

    # Breast cancer
    d = load_breast_cancer()
    df = pd.DataFrame(d.data, columns=d.feature_names)
    df["target"] = d.target
    datasets["breast_cancer"] = {
        "df": df,
        "target": "target",
        "description": "Wisconsin breast cancer dataset. Features are computed from digitized images of fine needle aspirates of breast mass. Predict malignant (0) vs benign (1).",
    }

    # Heart disease (UCI via sklearn-compatible fetch or manual)
    try:
        from sklearn.datasets import fetch_openml
        heart = fetch_openml(name="heart-statlog", version=1, as_frame=True, parser="auto")
        df = heart.frame.copy()
        # encode target
        le = LabelEncoder()
        df["target"] = le.fit_transform(df[heart.target.name])
        if heart.target.name != "target":
            df = df.drop(columns=[heart.target.name])
        # encode categoricals
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "category":
                le2 = LabelEncoder()
                df[col] = le2.fit_transform(df[col].astype(str))
        datasets["heart_disease"] = {
            "df": df,
            "target": "target",
            "description": "Heart disease (heart-statlog) dataset. Features include age, sex, chest pain type, resting blood pressure, cholesterol, etc. Predict presence (1) or absence (0) of heart disease.",
        }
        print("heart_disease loaded from OpenML", flush=True)
    except Exception as e:
        print(f"heart_disease OpenML load failed ({e}), skipping", flush=True)

    # Sonar
    try:
        from sklearn.datasets import fetch_openml
        sonar = fetch_openml(name="sonar", version=1, as_frame=True, parser="auto")
        df = sonar.frame.copy()
        le = LabelEncoder()
        df["target"] = le.fit_transform(df[sonar.target.name])
        if sonar.target.name != "target":
            df = df.drop(columns=[sonar.target.name])
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "category":
                le2 = LabelEncoder()
                df[col] = le2.fit_transform(df[col].astype(str))
        datasets["sonar"] = {
            "df": df,
            "target": "target",
            "description": "Sonar dataset. 60 frequency-band energy features from sonar signals bounced off a metal cylinder vs a rock. Predict mine (1) or rock (0).",
        }
        print("sonar loaded from OpenML", flush=True)
    except Exception as e:
        print(f"sonar OpenML load failed ({e}), skipping", flush=True)

    return datasets


# ---------------------------------------------------------------------------
# Downstream evaluation
# ---------------------------------------------------------------------------
def get_classifiers():
    return {
        "LR": LogisticRegression(max_iter=1000, random_state=0),
        "DT": DecisionTreeClassifier(random_state=0),
        "RF": RandomForestClassifier(n_estimators=100, random_state=0),
        "XGB": xgb.XGBClassifier(n_estimators=100, random_state=0, use_label_encoder=False, eval_metric="logloss", verbosity=0),
    }


def evaluate_downstream(X_train, y_train, X_test, y_test, classes):
    results = {}
    for clf_name, clf in get_classifiers().items():
        try:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)
            acc = accuracy_score(y_test, y_pred)
            auc = compute_auc(y_test, y_proba, classes)
            results[clf_name] = {"acc": acc, "auc": auc}
        except Exception as e:
            print(f"    Classifier {clf_name} failed: {e}", flush=True)
            results[clf_name] = {"acc": np.nan, "auc": np.nan}
    return results


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------
def main():
    print("Loading datasets...", flush=True)
    datasets = load_datasets()
    print(f"Datasets loaded: {list(datasets.keys())}", flush=True)

    seeds = [0, 1, 2, 3, 4]
    caafe_iterations = 2  # keep low for speed; each iteration calls the LLM once

    all_results = []

    for ds_name, ds_info in datasets.items():
        df_full = ds_info["df"].copy()
        target_col = ds_info["target"]
        description = ds_info["description"]

        print(f"\n{'='*60}", flush=True)
        print(f"Dataset: {ds_name} | shape: {df_full.shape}", flush=True)
        print(f"{'='*60}", flush=True)

        for seed in seeds:
            print(f"\n  Seed {seed}...", flush=True)

            df_train, df_test = train_test_split(
                df_full, test_size=0.3, random_state=seed, stratify=df_full[target_col]
            )
            df_train = df_train.reset_index(drop=True)
            df_test = df_test.reset_index(drop=True)

            classes = sorted(df_full[target_col].unique())

            # --- Baseline (no feature engineering) ---
            df_train_num = make_numeric(df_train)
            df_test_num = make_numeric(df_test)

            X_train_base = df_train_num.drop(columns=[target_col]).values
            y_train = df_train_num[target_col].values
            X_test_base = df_test_num.drop(columns=[target_col]).values
            y_test = df_test_num[target_col].values

            baseline_res = evaluate_downstream(X_train_base, y_train, X_test_base, y_test, classes)
            for clf_name, metrics in baseline_res.items():
                all_results.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "method": "baseline",
                    "classifier": clf_name,
                    "acc": metrics["acc"],
                    "auc": metrics["auc"],
                })
                print(f"  [baseline] {clf_name}: acc={metrics['acc']:.4f}, auc={metrics['auc']:.4f}", flush=True)

            # --- CAAFE feature engineering ---
            print(f"  Running CAAFE (Ollama/{OLLAMA_MODEL}, {caafe_iterations} iterations)...", flush=True)
            caafe_code = ""
            try:
                caafe_code = generate_features_ollama(
                    df_train.copy(),
                    description,
                    target_col,
                    iterations=caafe_iterations,
                )
                print(f"  CAAFE code generated ({len(caafe_code)} chars)", flush=True)
                if caafe_code:
                    print(f"  Generated code:\n{caafe_code[:500]}{'...' if len(caafe_code) > 500 else ''}", flush=True)
            except Exception as e:
                print(f"  CAAFE generation failed: {e}", flush=True)
                caafe_code = ""

            # Apply generated code to train/test
            try:
                df_train_fe = run_llm_code(caafe_code, df_train.drop(columns=[target_col]))
                df_test_fe = run_llm_code(caafe_code, df_test.drop(columns=[target_col]))
            except Exception as e:
                print(f"  Applying CAAFE code failed: {e}, falling back to original features", flush=True)
                df_train_fe = df_train.drop(columns=[target_col])
                df_test_fe = df_test.drop(columns=[target_col])

            df_train_fe[target_col] = y_train
            df_test_fe[target_col] = y_test

            df_train_fe_num = make_numeric(df_train_fe)
            df_test_fe_num = make_numeric(df_test_fe)

            X_train_fe = df_train_fe_num.drop(columns=[target_col]).values
            X_test_fe = df_test_fe_num.drop(columns=[target_col]).values

            caafe_res = evaluate_downstream(X_train_fe, y_train, X_test_fe, y_test, classes)
            for clf_name, metrics in caafe_res.items():
                all_results.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "method": "caafe",
                    "classifier": clf_name,
                    "acc": metrics["acc"],
                    "auc": metrics["auc"],
                    "caafe_code_len": len(caafe_code),
                })
                print(f"  [caafe]    {clf_name}: acc={metrics['acc']:.4f}, auc={metrics['auc']:.4f}", flush=True)

    # Save results
    results_df = pd.DataFrame(all_results)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "caafe_results.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}", flush=True)
    print(results_df.groupby(["dataset", "method", "classifier"])[["acc", "auc"]].mean().round(4).to_string())

    return results_df


if __name__ == "__main__":
    main()
