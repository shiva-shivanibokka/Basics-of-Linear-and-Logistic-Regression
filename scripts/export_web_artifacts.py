"""Export the JSON artifacts that drive the web playground (web/public/).

Everything here is *computed*, not transcribed. The script fits the same
pipelines the notebooks build, then writes three files:

  headline.json  - the metrics every panel cites
  model.json     - the fitted coefficients, scaler statistics and category
                   vocabulary, which is all the browser needs to run both
                   models itself with no server and no ML runtime
  charts.json    - the sampled points, curves and sweeps the charts draw

Two checks keep the site honest, and neither is optional in CI:

  notebooks -> here   every metric this script computes is compared against the
                      value the notebooks recorded in _notebook_headline.json.
                      If the notebooks and this script ever disagree about what
                      the model scores, the build fails rather than shipping the
                      more flattering number.
  here -> web/public  `--check` recomputes every artifact and compares it to the
                      committed file instead of overwriting it, so an artifact
                      left stale by an edit fails the build.

Usage:
    python scripts/export_web_artifacts.py            # write the artifacts
    python scripts/export_web_artifacts.py --check    # verify the committed ones
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "web", "public")
sys.path.insert(0, ROOT)

import diamonds_pipeline as dp  # noqa: E402

SCATTER_POINTS = 1200      # sampled test rows drawn in the diagnostic scatters
ROC_POINTS = 220           # thinned ROC vertices; the full curve is ~10k
SWEEP_STEPS = 101          # decision thresholds in the confusion-matrix sweep
LEAK_SIZES = [100, 300, 1000, 3000, 10000, 30000]
LEAK_REPEATS = 15
THRESHOLD_SEEDS = 30


def _round(value, places=6):
    """Recursively round to a fixed number of decimal places.

    For anything a reader sees. Not for model parameters or predicted
    probabilities — see `_significant`.
    """
    if isinstance(value, dict):
        return {k: _round(v, places) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v, places) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    return round(float(value), places)


def _significant(value, digits=15):
    """Recursively round to significant digits, keeping the artifact diffable.

    Decimal places are the wrong unit for these files. A predicted probability
    of 5.6e-9 rounded to twelve decimal places keeps four significant figures,
    which is enough to make the browser look like it disagrees with
    scikit-learn when the only thing that disagreed was the export. Significant
    digits hold the same relative precision at every magnitude, and fifteen of
    them round-trips a double.
    """
    if isinstance(value, dict):
        return {k: _significant(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_significant(v, digits) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(f"{float(value):.{digits}g}")


# ── the fits every artifact is derived from ───────────────────────────────────

def fit_everything():
    """Fit both notebooks' models once and hand back everything downstream needs."""
    raw = sns.load_dataset("diamonds").copy()   # untouched, to price the data fix
    df = dp.load_diamonds()                     # impossible dimensions marked missing

    # Regression, exactly as basic_linear_regression.ipynb does it.
    X_train, X_test, y_train, y_test = dp.split_regression(df)
    numeric, categorical = dp.feature_types(X_train)
    baseline = dp.regression_pipeline(dp.build_preprocess(numeric, categorical))
    baseline.fit(X_train, y_train)
    log_target = dp.log_target_pipeline(dp.build_preprocess(numeric, categorical))
    log_target.fit(X_train, y_train)

    # The same log-target model on the uncleaned frame, to price the data fix.
    raw_train, raw_test, raw_y_train, raw_y_test = dp.split_regression(raw)
    raw_numeric, raw_categorical = dp.feature_types(raw_train)
    raw_log = dp.log_target_pipeline(dp.build_preprocess(raw_numeric, raw_categorical))
    raw_log.fit(raw_train, raw_y_train)

    # Classification, exactly as basic_logistic_regression.ipynb does it.
    C_train, C_test, c_train, c_test, threshold = dp.split_classification(df)
    c_numeric, c_categorical = dp.feature_types(C_train)
    classifier = dp.classification_pipeline(dp.build_preprocess(c_numeric, c_categorical))
    classifier.fit(C_train, c_train)

    return {
        "raw": raw, "df": df,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "numeric": numeric, "categorical": categorical,
        "baseline": baseline, "log_target": log_target,
        "raw_log": raw_log, "raw_y_test": raw_y_test, "raw_test": raw_test,
        "C_train": C_train, "C_test": C_test, "c_train": c_train, "c_test": c_test,
        "threshold": threshold, "classifier": classifier,
    }


def build_headline(fit):
    y_test = fit["y_test"]
    pred_base = fit["baseline"].predict(fit["X_test"])
    pred_log = fit["log_target"].predict(fit["X_test"])
    pred_raw = fit["raw_log"].predict(fit["raw_test"])

    c_test = fit["c_test"]
    pred_class = fit["classifier"].predict(fit["C_test"])
    proba = fit["classifier"].predict_proba(fit["C_test"])[:, 1]
    matrix = confusion_matrix(c_test, pred_class)

    raw = fit["raw"]
    return {
        "dataset": {
            "rows": int(len(raw)),
            "features": int(raw.shape[1] - 1),
            "impossible_rows": dp.count_impossible_dimensions(raw),
            "missing_cells": int(fit["df"][dp.DIMENSIONS].isna().sum().sum()),
            "train_rows": int(len(fit["X_train"])),
            "test_rows": int(len(y_test)),
        },
        "regression_baseline": {
            "r2": r2_score(y_test, pred_base),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred_base))),
            "n_test": int(len(y_test)),
        },
        "regression_log_target": {
            "r2": r2_score(y_test, pred_log),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred_log))),
        },
        "regression_log_target_uncleaned": {
            "r2": r2_score(fit["raw_y_test"], pred_raw),
            "rmse": float(np.sqrt(mean_squared_error(fit["raw_y_test"], pred_raw))),
        },
        "classification": {
            "accuracy": accuracy_score(c_test, pred_class),
            "n_test": int(len(c_test)),
            "threshold": float(fit["threshold"]),
        },
        "classification_probabilities": {
            "precision": precision_score(c_test, pred_class),
            "recall": recall_score(c_test, pred_class),
            "f1": f1_score(c_test, pred_class),
            "roc_auc": roc_auc_score(c_test, proba),
            "log_loss": log_loss(c_test, proba),
        },
        "confusion": {
            "tn": int(matrix[0][0]), "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]), "tp": int(matrix[1][1]),
        },
    }


# ── model.json: everything the browser needs to run both models itself ────────

def _layout_for(pipeline, numeric, categorical):
    """One explicit, ordered description of how to build the feature vector.

    An earlier version shipped the numeric statistics and the category
    vocabulary as separate objects and left the consumer to walk them in the
    right order. That is a trap: these files are written with sorted keys, so
    the categorical object serializes as clarity/color/cut while the
    coefficients are ordered cut/color/clarity. Anything iterating the file's
    key order built the one-hot block transposed and predicted a confidently
    wrong price. Order now travels *in* the data instead of being implied by it.
    """
    preprocess = pipeline.named_steps["preprocess"]
    numeric_steps = preprocess.named_transformers_["num"]
    encoder = preprocess.named_transformers_["cat"].named_steps["onehot"]
    scaler = numeric_steps.named_steps["scaler"]
    imputer = numeric_steps.named_steps["imputer"]

    layout = []
    for position, column in enumerate(numeric):
        layout.append({
            "kind": "numeric",
            "column": column,
            "median": float(imputer.statistics_[position]),
            "mean": float(scaler.mean_[position]),
            "scale": float(scaler.scale_[position]),
        })
    for column, values, drop_index in zip(
        categorical, encoder.categories_, encoder.drop_idx_, strict=True
    ):
        for index, value in enumerate(values):
            if index == int(drop_index):
                continue
            layout.append({"kind": "category", "column": column, "category": str(value)})

    expected = dp.feature_names(pipeline)
    produced = [e["column"] if e["kind"] == "numeric" else f"{e['column']}_{e['category']}"
                for e in layout]
    assert produced == expected, (
        "the exported layout does not match the fitted column order:\n"
        f"  layout:   {produced}\n  pipeline: {expected}"
    )
    return layout, expected


def build_model(fit):
    """Export the fitted parameters so the page can predict without a backend.

    A linear model is a dot product, and so is a logistic one up to a sigmoid.
    Shipping the scaler statistics, the category vocabulary and the
    coefficients means the browser reproduces scikit-learn's arithmetic
    exactly, with no API to host, keep warm, or watch go down.

    The two notebooks split the data differently — the classifier stratifies,
    the regression does not — so they fit *different* scalers on different
    training rows. Each model therefore carries its own layout. Sharing one
    would standardize the inputs with the regression's statistics and then
    apply the classifier's coefficients to them, which is wrong everywhere and
    badly wrong out in the tails where a probability is near 0 or 1.
    """
    regression_layout, regression_columns = _layout_for(
        fit["baseline"], fit["numeric"], fit["categorical"])
    classification_numeric, classification_categorical = dp.feature_types(fit["C_train"])
    classification_layout, classification_columns = _layout_for(
        fit["classifier"], classification_numeric, classification_categorical)

    encoder = (fit["baseline"].named_steps["preprocess"]
               .named_transformers_["cat"].named_steps["onehot"])
    categories = {}
    for column, values, drop_index in zip(
        fit["categorical"], encoder.categories_, encoder.drop_idx_, strict=True
    ):
        values = [str(v) for v in values]
        categories[column] = {
            "categories": values,
            "dropped": values[int(drop_index)],
        }

    train = fit["X_train"]
    ranges = {}
    for column in fit["numeric"]:
        series = train[column].dropna()
        ranges[column] = {
            "min": float(series.quantile(0.001)),
            "max": float(series.quantile(0.999)),
            "default": float(series.median()),
            "step": float(round((series.quantile(0.999) - series.quantile(0.001)) / 200, 4)) or 0.01,
        }

    log_regressor = fit["log_target"].named_steps["model"].regressor_
    logistic = fit["classifier"].named_steps["model"]

    return {
        "numeric": list(fit["numeric"]),
        "categorical": categories,
        "ranges": ranges,
        "price_threshold": float(fit["threshold"]),
        "regression": {
            "layout": regression_layout,
            "columns": regression_columns,
            "linear": {
                "coef": [float(v) for v in fit["baseline"].named_steps["model"].coef_],
                "intercept": float(fit["baseline"].named_steps["model"].intercept_),
            },
            "log_target": {
                "coef": [float(v) for v in log_regressor.coef_],
                "intercept": float(log_regressor.intercept_),
                "note": "predicts log1p(price); apply expm1 to the result",
            },
        },
        "classification": {
            "layout": classification_layout,
            "columns": classification_columns,
            "logistic": {
                "coef": [float(v) for v in logistic.coef_[0]],
                "intercept": float(logistic.intercept_[0]),
                "note": "predicts P(price > training median); apply the logistic sigmoid",
            },
        },
    }


# ── charts.json ───────────────────────────────────────────────────────────────

def build_fixtures(fit):
    """Golden inputs and scikit-learn's answers for them.

    The page does the model arithmetic itself in JavaScript. That is only
    trustworthy if it agrees with the library it is imitating, so these rows
    are re-predicted in the browser's own code by `web/scripts/check-predict.mjs`
    and compared against what scikit-learn produced here. A rounding slip, a
    mis-ordered one-hot column or a forgotten `expm1` shows up as a failing
    build rather than as a wrong price on a public page.
    """
    rng = np.random.RandomState(7)
    test = fit["X_test"]
    sampled = rng.choice(len(test), size=25, replace=False)

    # A random sample of 10,788 rows will almost certainly miss the handful with
    # a missing dimension, which would leave the imputation branch of the
    # browser's arithmetic untested. Pin any such rows into the fixture set.
    missing = np.flatnonzero(test[dp.DIMENSIONS].isna().any(axis=1).to_numpy())
    rows = test.iloc[sorted(set(sampled.tolist()) | set(missing.tolist()))]

    price = fit["baseline"].predict(rows)
    price_log = fit["log_target"].predict(rows)
    probability = fit["classifier"].predict_proba(rows)[:, 1]

    cases = []
    for position, (_, row) in enumerate(rows.iterrows()):
        cases.append({
            "input": {column: (None if (column in fit["numeric"] and np.isnan(row[column]))
                               else (float(row[column]) if column in fit["numeric"]
                                     else str(row[column])))
                      for column in list(fit["numeric"]) + list(fit["categorical"])},
            "linear": float(price[position]),
            "log_target": float(price_log[position]),
            "logistic": float(probability[position]),
        })
    return cases


def build_charts(fit):
    rng = np.random.RandomState(0)
    y_test = fit["y_test"].to_numpy()
    pred_base = fit["baseline"].predict(fit["X_test"])
    pred_log = fit["log_target"].predict(fit["X_test"])
    pick = rng.choice(len(y_test), size=min(SCATTER_POINTS, len(y_test)), replace=False)
    pick.sort()

    proba = fit["classifier"].predict_proba(fit["C_test"])[:, 1]
    c_test = fit["c_test"].to_numpy()
    # Resampled onto a fixed grid rather than thinned by index.
    #
    # `roc_curve` returns one vertex per distinct probability, and how many
    # distinct probabilities exist depends on the last few bits of the fit — a
    # Linux runner produced 226 where Windows produced 224. Thinning by index
    # then makes the artifact's *length* platform-dependent, which is a real
    # structural difference rather than rounding, so the staleness check
    # correctly rejected it. Interpolating onto a fixed false-positive grid
    # gives the same curve, the same length, everywhere.
    # The grid is deliberately uneven. At AUC 0.998 the whole shape of the
    # curve is in the first few percent of false-positive rate, where it climbs
    # almost vertically; sampling evenly would spend 95% of the points drawing
    # a flat line along the top and render the interesting corner as a right
    # angle.
    fpr, tpr, _ = roc_curve(c_test, proba)
    grid = np.unique(np.concatenate([
        np.linspace(0.0, 0.05, ROC_POINTS // 2),
        np.linspace(0.05, 1.0, ROC_POINTS - ROC_POINTS // 2),
    ]))
    roc = [[float(x), float(np.interp(x, fpr, tpr))] for x in grid]

    sweep = []
    positives = c_test == 1
    for i in range(SWEEP_STEPS):
        cut = i / (SWEEP_STEPS - 1)
        flagged = proba >= cut
        sweep.append({
            "t": round(cut, 3),
            "tp": int(np.sum(flagged & positives)),
            "fp": int(np.sum(flagged & ~positives)),
            "fn": int(np.sum(~flagged & positives)),
            "tn": int(np.sum(~flagged & ~positives)),
        })

    def coefficient_table(pipeline, model_coefs):
        names = dp.feature_names(pipeline)
        numeric = set(fit["numeric"])
        order = np.argsort(np.abs(model_coefs))[::-1][:15]
        return [{
            "name": names[i],
            "value": float(model_coefs[i]),
            "kind": "numeric" if names[i] in numeric else "category",
        } for i in order]

    impossible = fit["raw"][(fit["raw"][dp.DIMENSIONS] == 0).any(axis=1)]
    return {
        "scatter": {
            "actual": [float(y_test[i]) for i in pick],
            "baseline": [float(pred_base[i]) for i in pick],
            "log_target": [float(pred_log[i]) for i in pick],
        },
        "roc": roc,
        "sweep": sweep,
        "coefficients": {
            "linear": coefficient_table(fit["baseline"], fit["baseline"].named_steps["model"].coef_),
            "logistic": coefficient_table(
                fit["classifier"], fit["classifier"].named_steps["model"].coef_[0]),
        },
        "impossible_rows": [
            {"carat": float(r.carat), "cut": str(r.cut), "x": float(r.x),
             "y": float(r.y), "z": float(r.z), "price": int(r.price)}
            for r in impossible.head(8).itertuples()
        ],
        "leakage": build_leakage(fit),
    }


def build_leakage(fit):
    """Measure what three leaks actually cost, rather than asserting they are bad.

    The answer on this dataset is genuinely surprising and worth reporting as
    found: the preprocessing leak everyone is taught to fear is worth nothing
    at full size, while letting the target into the features is worth almost
    two accuracy points. That is the argument for structural discipline — you
    cannot see leakage in the score, so you have to see it in the code.
    """
    df = fit["df"]

    # 1. Preprocessing fit on train+test, swept across sample sizes.
    by_size = []
    for n in LEAK_SIZES:
        honest, leaky = [], []
        for seed in range(LEAK_REPEATS):
            sub = df.sample(n=min(n, len(df)), random_state=seed)
            y = sub["price"]
            X = sub.drop(columns=["price"])
            numeric, categorical = dp.feature_types(X)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)

            correct = dp.regression_pipeline(dp.build_preprocess(numeric, categorical))
            correct.fit(X_tr, y_tr)
            honest.append(r2_score(y_te, correct.predict(X_te)))

            everything = dp.build_preprocess(numeric, categorical).fit(X)   # sees the test rows
            model = LinearRegression().fit(everything.transform(X_tr), y_tr)
            leaky.append(r2_score(y_te, model.predict(everything.transform(X_te))))
        by_size.append({
            "n": int(min(n, len(df))),
            "correct": float(np.mean(honest)),
            "leaky": float(np.mean(leaky)),
            "worst_gap": float(np.max(np.array(leaky) - np.array(honest))),
        })

    # 2. Target leak: price left in the feature matrix.
    price = df["price"]
    provisional = (price > price.median()).astype(int)
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=dp.TEST_SIZE,
        random_state=dp.RANDOM_STATE, stratify=provisional)
    threshold = float(price.iloc[train_idx].median())
    labels_train = (price.iloc[train_idx] > threshold).astype(int)
    labels_test = (price.iloc[test_idx] > threshold).astype(int)

    def score(frame, columns_from):
        numeric, categorical = dp.feature_types(columns_from)
        pipe = dp.classification_pipeline(dp.build_preprocess(numeric, categorical))
        pipe.fit(frame.iloc[train_idx], labels_train)
        predictions = pipe.predict(frame.iloc[test_idx])
        return float(accuracy_score(labels_test, predictions))

    clean_features = df.drop(columns=["price"])
    correct_accuracy = score(clean_features, clean_features)
    target_leak_accuracy = score(df, df)

    # 3. Threshold leak: the label defined from every row's median, not the
    #    training rows'. On this data the two medians coincide, so it costs
    #    nothing here — which is luck, not method. Count how often that holds.
    differing = 0
    for seed in range(THRESHOLD_SEEDS):
        idx_train, _ = train_test_split(
            np.arange(len(df)), test_size=dp.TEST_SIZE, random_state=seed, stratify=provisional)
        if float(price.iloc[idx_train].median()) != float(price.median()):
            differing += 1

    return {
        "by_size": by_size,
        "target_leak": {
            "correct": correct_accuracy,
            "leaky": target_leak_accuracy,
        },
        "threshold": {
            "train_median": threshold,
            "all_median": float(price.median()),
            "seeds_checked": THRESHOLD_SEEDS,
            "seeds_where_medians_differ": differing,
        },
    }


# ── the notebook cross-check ──────────────────────────────────────────────────

def check_against_notebooks(headline) -> None:
    """Fail if the notebooks and this script disagree about any shared metric.

    Compared numerically with a tolerance, because BLAS thread counts move the
    last digits of a least-squares fit without changing anything a reader could
    see. Anything larger than that is real drift and stops the build.
    """
    path = dp.NOTEBOOK_NUMBERS
    if not os.path.exists(path):
        raise SystemExit(
            f"{os.path.basename(path)} is missing. Run both notebooks first — the "
            "artifacts are only trustworthy if the notebooks agree with them."
        )
    with open(path, encoding="utf-8") as f:
        recorded = json.load(f)

    problems = []
    for section, values in recorded.items():
        if section not in headline:
            problems.append(f"{section}: recorded by a notebook but not computed here")
            continue
        for key, notebook_value in values.items():
            if key not in headline[section]:
                problems.append(f"{section}.{key}: recorded as {notebook_value} but not computed here")
                continue
            computed = float(headline[section][key])
            tolerance = max(abs(computed), 1.0) * 1e-6
            if abs(computed - float(notebook_value)) > tolerance:
                problems.append(
                    f"{section}.{key}: notebook says {notebook_value}, this script computes {computed}")

    if problems:
        raise SystemExit(
            "The notebooks and the exporter disagree:\n  "
            + "\n  ".join(problems)
            + "\n\nRe-run both notebooks, or fix whichever one is wrong. Do not "
              "reconcile them by editing the recorded numbers."
        )
    total = sum(len(v) for v in recorded.values())
    print(f"[check] {total} metrics agree across {len(recorded)} notebook sections.")


# ── write / verify ────────────────────────────────────────────────────────────

def build_all():
    fit = fit_everything()
    headline = build_headline(fit)
    check_against_notebooks(headline)
    return {
        "headline.json": _round(headline),
        # Model parameters and golden predictions are not display numbers: they
        # are compared against scikit-learn to nine significant figures, so they
        # keep full relative precision rather than a fixed number of decimals.
        "model.json": _significant(build_model(fit)),
        "charts.json": _round(build_charts(fit), 5),
        "fixtures.json": _significant(build_fixtures(fit)),
    }


def write(artifacts) -> None:
    os.makedirs(OUT, exist_ok=True)
    for name, payload in artifacts.items():
        path = os.path.join(OUT, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"[write] {name} ({os.path.getsize(path) // 1024} KB)")


DRIFT_TOLERANCE = 1e-6


def _drift(fresh, committed, path="", problems=None):
    """Compare two artifacts numerically, reporting every difference that matters.

    Not `fresh == committed`. A least-squares fit is a sum over 43,000 rows, and
    the order BLAS chooses to add them in depends on the thread count and the
    CPU, so the same code on a CI runner and on a laptop agrees to about twelve
    significant figures rather than exactly. Exact equality would make this
    check fail on every run for a reason no reader could ever see, which is the
    fastest way to teach a team to ignore a red build.

    Structure is still compared exactly — a missing key or a changed length is
    a real change, never rounding.
    """
    problems = [] if problems is None else problems

    if isinstance(fresh, dict):
        if not isinstance(committed, dict):
            problems.append(f"{path}: expected an object, found {type(committed).__name__}")
        else:
            for key in sorted(set(fresh) | set(committed)):
                if key not in committed:
                    problems.append(f"{path}.{key}: missing from the committed file")
                elif key not in fresh:
                    problems.append(f"{path}.{key}: in the committed file but no longer produced")
                else:
                    _drift(fresh[key], committed[key], f"{path}.{key}", problems)
    elif isinstance(fresh, list):
        if not isinstance(committed, list):
            problems.append(f"{path}: expected a list, found {type(committed).__name__}")
        elif len(fresh) != len(committed):
            problems.append(f"{path}: {len(fresh)} entries now, {len(committed)} committed")
        else:
            for index, (a, b) in enumerate(zip(fresh, committed, strict=True)):
                _drift(a, b, f"{path}[{index}]", problems)
    elif isinstance(fresh, (int, float)) and not isinstance(fresh, bool):
        if not isinstance(committed, (int, float)) or isinstance(committed, bool):
            problems.append(f"{path}: {fresh} is no longer a number in the committed file")
        elif abs(fresh - committed) > max(abs(fresh), 1.0) * DRIFT_TOLERANCE:
            problems.append(f"{path}: computes {fresh}, committed {committed}")
    elif fresh != committed:
        problems.append(f"{path}: computes {fresh!r}, committed {committed!r}")

    return problems


def check(artifacts) -> None:
    """Compare freshly computed artifacts against the committed ones."""
    problems = []
    for name, payload in artifacts.items():
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            problems.append(f"{name}: not committed")
            continue
        with open(path, encoding="utf-8") as f:
            committed = json.load(f)
        problems.extend(_drift(payload, committed, name))

    if problems:
        shown = problems[:12]
        more = f"\n  ... and {len(problems) - len(shown)} more" if len(problems) > len(shown) else ""
        raise SystemExit(
            "Committed artifacts are stale:\n  " + "\n  ".join(shown) + more
            + "\n\nRun: python scripts/export_web_artifacts.py"
        )
    print(f"[check] all {len(artifacts)} committed artifacts match what the code produces.")


def main() -> None:
    artifacts = build_all()
    if "--check" in sys.argv:
        check(artifacts)
    else:
        write(artifacts)


if __name__ == "__main__":
    main()
