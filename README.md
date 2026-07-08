# Linear & Logistic Regression — End-to-End Fundamentals

![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![Notebooks](https://img.shields.io/badge/format-Jupyter-F37626)

> Two clean, fully-reproducible notebooks that build linear and logistic regression the right way — Scikit-Learn `Pipeline`s, leakage-free preprocessing, honest evaluation, and model interpretation — on the seaborn **diamonds** dataset.

---

## Recruiter TL;DR

- **What it is:** a paired set of Jupyter notebooks implementing **linear regression** (predict a diamond's price) and **logistic regression** (predict whether it's above the median price), end-to-end, with production-style preprocessing pipelines.
- **Hardest problem solved well:** *preventing data leakage* — all preprocessing and even the classification threshold are learned from the **training set only**, enforced structurally through `Pipeline` + `ColumnTransformer` rather than by convention.
- **Measured results (reproducible, `random_state=42`):** linear R² **0.927** / RMSE **≈ $1,076** after a log-target transform; logistic **97.7%** accuracy, **0.998** ROC-AUC on a 10,788-row hold-out set.

---

## Overview / Motivation

Linear and logistic regression are the foundation of applied machine learning — and the place where most people quietly pick up bad habits (fitting the scaler on the whole dataset, encoding categories before splitting, reading accuracy off an imbalanced set). This project exists to demonstrate the fundamentals done *correctly*, with the reasoning made explicit at every step, so it doubles as a study reference and a portfolio piece.

It deliberately keeps the model simple and puts the effort where it actually matters in practice: **the preprocessing pipeline, the train/test discipline, and the evaluation.** Those skills transfer directly to more complex models; a linear model with a leaky pipeline does not.

**Who it's for:** anyone learning ML fundamentals, and reviewers who want to see whether a candidate understands *why* the workflow is shaped the way it is — not just how to call `.fit()`.

---

## Features

- **Two parallel notebooks** driven by the same dataset — regression and classification — so the difference in loss, output, and metrics is easy to compare directly.
- **Leakage-free preprocessing** via `ColumnTransformer` + `Pipeline`: imputation, scaling, and encoding are all fit on training data only and applied to the test set automatically during `.predict()`.
- **Separate numeric and categorical tracks** — median imputation + standardization for numbers; most-frequent imputation + one-hot encoding (with `drop="first"` and `handle_unknown="ignore"`) for categories.
- **Training-median classification threshold** — the `HighPrice` label is derived *after* the split from the training median, so the test rows never influence the cutoff.
- **A principled model improvement, shown with evidence** — a `TransformedTargetRegressor` log-target step that measurably reduces RMSE, motivated by the residual plot.
- **Interpretation, not just scoring** — coefficient bar charts in both notebooks show which features drive price / push a diamond above the median.
- **Full evaluation suite** — R², RMSE, and residual diagnostics for regression; accuracy, precision, recall, F1, confusion matrix, ROC-AUC, and log loss for classification.
- **Self-contained & reproducible** — the dataset ships with seaborn (one line, no download/auth), and the notebooks are committed with their outputs and plots.

---

## Architecture

The core idea is that **preprocessing and the model live inside one `Pipeline` object**, so there is exactly one place where data transformations are defined and no way to accidentally fit them on the test set.

```mermaid
flowchart LR
    A[diamonds dataset<br/>53,940 rows] --> B{train_test_split<br/>80 / 20}
    B --> C[X_train]
    B --> D[X_test]
    C --> E[ColumnTransformer]
    E --> F[Numeric track<br/>SimpleImputer median<br/>then StandardScaler]
    E --> G[Categorical track<br/>SimpleImputer most_frequent<br/>then OneHotEncoder drop_first]
    F --> H[Estimator]
    G --> H
    H --> I[LinearRegression<br/>or LogisticRegression]
    D -. transform only .-> I
    I --> J[Predictions + Evaluation]
```

**Why this shape?** The alternative — transforming a dataframe manually and then splitting — is simpler to write but leaks test-set statistics (medians, category vocabularies, scaling parameters) into training. Wrapping everything in a `Pipeline` makes the correct behavior the *default*: `.fit()` touches only training data, `.predict()` re-applies the learned transforms to the test set. The cost is a slightly steeper learning curve around `ColumnTransformer`; the benefit is a workflow that stays correct as it grows.

The two notebooks share this pipeline and differ only in the target and the final estimator:

```mermaid
flowchart TD
    P[diamonds: price] --> L[basic_linear_regression.ipynb<br/>LinearRegression --> price in dollars]
    P --> T[Binarize at TRAINING median<br/>HighPrice = price greater than median]
    T --> C[basic_logistic_regression.ipynb<br/>LogisticRegression --> above/below median]
```

---

## Tech Stack

| Library | Version | Purpose |
|---|---|---|
| Python | 3.12 | Core language |
| NumPy | ≥1.24 | Numerical operations |
| Pandas | ≥2.0 | Data loading & manipulation |
| seaborn | ≥0.12 | Bundled `diamonds` dataset + plotting |
| Scikit-Learn | ≥1.3 (developed on 1.8) | Pipelines, preprocessing, models, metrics |
| Matplotlib | ≥3.7 | Regression diagnostics, confusion matrix, ROC curve |
| Jupyter | ≥1.0 | Notebook runtime |

Exact pins are in [`requirements.txt`](requirements.txt).

---

## Skills Demonstrated

- **Supervised ML** — regression and binary classification from data prep through evaluation
- **Data preprocessing pipeline design** — `Pipeline` + `ColumnTransformer` with per-type transformers
- **Data-leakage prevention** — train-only fitting of imputers, scalers, encoders, *and* the label threshold
- **Feature engineering & encoding** — median/most-frequent imputation, standardization, one-hot encoding, dummy-trap avoidance
- **Model evaluation & metric selection** — choosing and interpreting the right metrics per task, not just accuracy
- **Model interpretation** — reading standardized coefficients and log-odds to explain predictions
- **Target transformation** — log-target modeling to address heteroscedastic residuals, validated against a baseline
- **Reproducible analysis** — fixed seeds, self-contained data, committed outputs

---

## Getting Started

**Prerequisites:** Python 3.10+ (developed on 3.12).

```bash
# 1. Clone
git clone <your-repo-url>
cd Basics-of-Linear-and-Logistic-Regression

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter and open either notebook
jupyter notebook
```

Then open `basic_linear_regression.ipynb` or `basic_logistic_regression.ipynb` and **Run All**. No dataset download or configuration is needed — the data is fetched by seaborn on first use:

```python
import seaborn as sns
df = sns.load_dataset("diamonds")   # ~54k rows, cached locally after first run
```

---

## Usage

The entire modeling workflow is one `Pipeline`. Fitting and predicting looks like this (from `basic_linear_regression.ipynb`):

```python
numeric_pipeline_reg = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline_reg = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
])

preprocess = ColumnTransformer(transformers=[
    ("num", numeric_pipeline_reg, numeric_features_reg),
    ("cat", categorical_pipeline_reg, categorical_features_reg),
], remainder="drop")

lin_reg_pipeline = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", LinearRegression()),
])

lin_reg_pipeline.fit(X_train, y_train)         # learns transforms + model on TRAIN only
y_pred = lin_reg_pipeline.predict(X_test)       # re-applies the same transforms to TEST
```

The log-target improvement swaps the final estimator without changing anything else:

```python
lin_reg_log = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", TransformedTargetRegressor(
        regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1)),
])
```

---

## Project Structure

```
Basics-of-Linear-and-Logistic-Regression/
├── basic_linear_regression.ipynb     # Regression: predict diamond price (R², RMSE, residuals, coefficients, log-target)
├── basic_logistic_regression.ipynb   # Classification: predict above/below median (full metric suite + ROC + coefficients)
├── requirements.txt                  # Pinned dependencies
├── LICENSE                           # MIT
├── .gitignore
└── README.md
```

---

## Testing

There is **no automated test suite** — this is an educational notebook project, not a library. The notebooks are self-verifying in the sense that they are committed *with their executed outputs*, and re-running top-to-bottom reproduces the reported metrics exactly (`random_state=42`). If this grew into a reusable package, the natural next step would be unit tests around an extracted preprocessing/model module.

---

## Deployment

**Not deployed** — and intentionally so. These are analysis notebooks meant to be read and run locally, not a service. There is no API layer, container, or CI pipeline. A realistic extension would be to factor the pipeline into a module and wrap it in a small FastAPI endpoint (`/predict`) with request logging, which is called out in the roadmap below.

---

## Impact / Results

All numbers below were produced by running the committed notebooks on the diamonds dataset with an 80/20 split (`random_state=42`, **10,788** test samples). They are reproducible, not illustrative.

### Linear Regression — predicting `price`

| Model | R² | RMSE |
|---|---|---|
| Baseline `LinearRegression` | 0.919 | ≈ $1,135 |
| **+ log-target transform** | **0.927** | **≈ $1,076** |

The residual plot on the baseline model fans out for expensive diamonds (heteroscedasticity). Modeling `log(price)` addresses it and cuts RMSE by ~$59 — a small but real, evidence-backed improvement rather than a guess.

### Logistic Regression — predicting `HighPrice` (above training median)

| Metric | Value |
|---|---|
| Accuracy | 0.977 |
| Precision | 0.979 |
| Recall | 0.975 |
| F1 Score | 0.977 |
| ROC-AUC | 0.998 |
| Log Loss | 0.058 |

Confusion matrix (test set): **TN 5284 · FP 113 · FN 133 · TP 5258** — near-symmetric, so the model performs equally well on both classes, consistent with the balanced median split.

---

## Roadmap / Future Work

- **`log(price)` for the primary regression narrative** — currently shown as an add-on comparison; could become the headline model.
- **Regularization comparison** — Ridge / Lasso vs. plain OLS, to introduce the bias-variance tradeoff.
- **Cross-validation** — replace the single split with `cross_val_score` for more stable metric estimates.
- **Extract a reusable module + tests** — move the pipeline out of the notebook so it can be unit-tested and imported.
- **Serving layer** — a minimal FastAPI `/predict` endpoint with request logging to demonstrate the training-to-serving handoff.

---

## License

Released under the [MIT License](LICENSE).

---

*Strong fundamentals → strong ML engineers.*
