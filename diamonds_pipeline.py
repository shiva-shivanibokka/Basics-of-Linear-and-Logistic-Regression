"""Shared data-loading and pipeline construction for both notebooks.

The notebooks build these pipelines inline, on purpose — watching a
`ColumnTransformer` be assembled step by step is the lesson, and hiding it
behind an import would defeat the point. This module exists so the *same*
construction can be imported by `scripts/export_web_artifacts.py` and by the
tests, and so the numbers the notebooks print can be checked against the
numbers the exporter computes.

If the inline notebook code and this module ever drift apart, the headline
check in the exporter fails, because the two would stop agreeing on the
metrics they each record.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK_NUMBERS = os.path.join(HERE, "_notebook_headline.json")
HEADLINE_DP = 6

# The three physical measurements. A diamond with a dimension of exactly zero
# has not been measured — it is a missing value recorded as a number.
DIMENSIONS = ["x", "y", "z"]


def load_diamonds() -> pd.DataFrame:
    """The seaborn diamonds dataset with impossible dimensions marked missing.

    20 of the 53,940 rows carry a 0.0 in x, y or z. Left alone they train the
    model on diamonds with no width, and they also make the imputer in the
    pipeline look like ceremony, because the raw frame has no NaN at all.
    Marking them missing is what gives the imputer something to do — and the
    median it fills them with then has to be learned from the training split
    only, which is the whole point of putting it inside the pipeline.
    """
    df = sns.load_dataset("diamonds").copy()
    df[DIMENSIONS] = df[DIMENSIONS].replace(0.0, np.nan)
    return df


def count_impossible_dimensions(df: pd.DataFrame) -> int:
    """How many rows carry a zero in x, y or z (call before `load_diamonds`)."""
    return int((df[DIMENSIONS] == 0).any(axis=1).sum())


def feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) for a feature frame."""
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric, categorical


def build_preprocess(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Median-impute + standardize numbers; mode-impute + one-hot categories.

    `drop="first"` avoids the dummy trap. It is paired with
    `handle_unknown="ignore"`, which is legal but ambiguous: an unseen category
    encodes as all zeros, and so does the dropped baseline category. Diamonds
    has a closed vocabulary, so nothing unseen ever arrives here — on data
    where it could, prefer `handle_unknown="infrequent_if_exist"`.
    """
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric),
            ("cat", categorical_pipeline, categorical),
        ],
        remainder="drop",
    )


def regression_pipeline(preprocess: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[("preprocess", preprocess), ("model", LinearRegression())])


def log_target_pipeline(preprocess: ColumnTransformer) -> Pipeline:
    """Same model, fit against log(price) and inverted back to dollars.

    Note this predicts the *median* price rather than the mean, because
    exponentiating a mean-of-logs is not the mean. On this data it still wins
    on RMSE; the residual plot is why it was tried.
    """
    return Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", TransformedTargetRegressor(
            regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1)),
    ])


def classification_pipeline(preprocess: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", LogisticRegression(max_iter=2000)),
    ])


def split_regression(df: pd.DataFrame):
    """80/20 split predicting price in dollars."""
    y = df["price"]
    X = df.drop(columns=["price"])
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def split_classification(df: pd.DataFrame):
    """80/20 split predicting "above the median price", thresholded on train only.

    Returns (X_train, X_test, y_train, y_test, threshold). The split is
    stratified on a provisional whole-data label, which only decides which rows
    go where; the label the model learns comes from the training median.
    """
    price = df["price"]
    X = df.drop(columns=["price"])
    provisional = (price > price.median()).astype(int)
    X_train, X_test, price_train, price_test = train_test_split(
        X, price, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=provisional
    )
    threshold = float(price_train.median())
    return (
        X_train, X_test,
        (price_train > threshold).astype(int),
        (price_test > threshold).astype(int),
        threshold,
    )


def feature_names(pipeline: Pipeline) -> list[str]:
    """Post-transform column names, with the ColumnTransformer prefix stripped."""
    raw = pipeline.named_steps["preprocess"].get_feature_names_out()
    return [name.split("__", 1)[-1] for name in raw]


def record_headline(section: str, **values) -> None:
    """Record the numbers a notebook computed, for the exporter to check.

    Merges into `_notebook_headline.json` at the repo root (path fixed relative
    to this file, so it lands there whatever the kernel's working directory
    is). Re-running one notebook rewrites only that notebook's section.
    """
    data = {}
    if os.path.exists(NOTEBOOK_NUMBERS):
        with open(NOTEBOOK_NUMBERS, encoding="utf-8") as f:
            data = json.load(f)
    data[section] = {
        key: (int(value) if isinstance(value, (int, np.integer)) and not isinstance(value, bool)
              else round(float(value), HEADLINE_DP))
        for key, value in values.items()
    }
    with open(NOTEBOOK_NUMBERS, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    print(f"[headline] recorded {section}: {data[section]}")
