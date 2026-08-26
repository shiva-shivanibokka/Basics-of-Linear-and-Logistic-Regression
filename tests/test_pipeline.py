"""Tests for the shared pipeline module.

These check the properties the notebooks *claim* — that the threshold and every
transformation are learned from the training split only, that the impossible
measurements are handled, and that the exported coefficients reproduce
scikit-learn exactly. A claim in a markdown cell is a comment; a claim with an
assert behind it is a guarantee.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import diamonds_pipeline as dp  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return sns.load_dataset("diamonds").copy()


@pytest.fixture(scope="module")
def cleaned():
    return dp.load_diamonds()


# ── the data-quality fix ──────────────────────────────────────────────────────

class TestImpossibleDimensions:
    def test_the_raw_data_really_does_contain_them(self, raw):
        assert dp.count_impossible_dimensions(raw) == 20

    def test_loading_marks_them_missing(self, cleaned):
        assert not (cleaned[dp.DIMENSIONS] == 0).any().any()
        assert int(cleaned[dp.DIMENSIONS].isna().sum().sum()) == 35

    def test_nothing_else_is_touched(self, raw, cleaned):
        assert len(cleaned) == len(raw)
        pd.testing.assert_series_equal(cleaned["price"], raw["price"])
        pd.testing.assert_series_equal(cleaned["carat"], raw["carat"])

    def test_the_imputer_now_has_work_to_do(self, raw, cleaned):
        """The whole point: on the raw frame the imputer is decoration."""
        assert raw.isna().sum().sum() == 0
        assert cleaned.isna().sum().sum() > 0


# ── leakage discipline, asserted rather than asserted-in-prose ────────────────

class TestNoLeakage:
    def test_scaler_statistics_come_from_the_training_rows_only(self, cleaned):
        X_train, X_test, y_train, _ = dp.split_regression(cleaned)
        numeric, categorical = dp.feature_types(X_train)
        pipeline = dp.regression_pipeline(dp.build_preprocess(numeric, categorical))
        pipeline.fit(X_train, y_train)

        scaler = (pipeline.named_steps["preprocess"]
                  .named_transformers_["num"].named_steps["scaler"])
        # Fitting sees the training rows *after* imputation, so compare against
        # the same median fill rather than against the raw column mean.
        filled = X_train[numeric].fillna(X_train[numeric].median())
        np.testing.assert_allclose(scaler.mean_, filled.mean().to_numpy(), rtol=1e-9)

        # And the test rows are demonstrably not in that statistic.
        combined = pd.concat([X_train[numeric], X_test[numeric]])
        combined = combined.fillna(combined.median())
        assert not np.allclose(scaler.mean_, combined.mean().to_numpy(), rtol=1e-9)

    def test_classification_threshold_is_the_training_median(self):
        """Built so the two medians differ — on diamonds they coincide, which
        would let a whole-data threshold pass this test by luck."""
        frame = pd.DataFrame({
            "price": list(range(100)),          # rows 0-79 train, 80-99 test by seed
            "feature": np.arange(100, dtype=float),
            "kind": ["a", "b"] * 50,
        })
        _, _, y_train, y_test, threshold = dp.split_classification(frame)
        train_rows = int(len(frame) * (1 - dp.TEST_SIZE))

        assert threshold != frame["price"].median(), (
            "this fixture is meant to make the two medians disagree")
        assert len(y_train) == train_rows
        # Exactly half the training rows sit above their own median.
        assert abs(int(y_train.sum()) - train_rows // 2) <= 1

    def test_fitting_never_reads_the_test_frame(self, cleaned):
        """Corrupt the test rows after fitting; the fitted model must not change."""
        X_train, X_test, y_train, y_test = dp.split_regression(cleaned)
        numeric, categorical = dp.feature_types(X_train)
        pipeline = dp.regression_pipeline(dp.build_preprocess(numeric, categorical))
        pipeline.fit(X_train, y_train)
        before = pipeline.named_steps["model"].coef_.copy()

        X_test.loc[:, "carat"] = 999.0
        pipeline.fit(X_train, y_train)
        np.testing.assert_array_equal(before, pipeline.named_steps["model"].coef_)


# ── encoder behaviour the notebooks rely on ───────────────────────────────────

class TestEncoding:
    def test_feature_types_splits_numeric_from_categorical(self, cleaned):
        numeric, categorical = dp.feature_types(cleaned.drop(columns=["price"]))
        assert numeric == ["carat", "depth", "table", "x", "y", "z"]
        assert categorical == ["cut", "color", "clarity"]

    def test_first_category_is_dropped_to_avoid_the_dummy_trap(self, cleaned):
        X_train, _, y_train, _ = dp.split_regression(cleaned)
        numeric, categorical = dp.feature_types(X_train)
        pipeline = dp.regression_pipeline(dp.build_preprocess(numeric, categorical))
        pipeline.fit(X_train, y_train)

        names = dp.feature_names(pipeline)
        # 6 numeric + (5-1) cut + (7-1) color + (8-1) clarity
        assert len(names) == 6 + 4 + 6 + 7
        assert "cut_Fair" not in names and "color_D" not in names and "clarity_I1" not in names

    def test_an_unseen_category_is_indistinguishable_from_the_baseline(self, cleaned):
        """`drop="first"` with `handle_unknown="ignore"` is legal but ambiguous.

        Both an unknown category and the dropped baseline encode as all zeros,
        so the model cannot tell them apart. Diamonds has a closed vocabulary so
        this never fires in the notebooks, but the behaviour should be pinned
        rather than discovered later on data where it does.
        """
        X_train, _, y_train, _ = dp.split_regression(cleaned)
        numeric, categorical = dp.feature_types(X_train)
        pipeline = dp.regression_pipeline(dp.build_preprocess(numeric, categorical))
        pipeline.fit(X_train, y_train)

        baseline_row = X_train.iloc[[0]].copy()
        baseline_row["cut"] = "Fair"          # the dropped category
        unknown_row = X_train.iloc[[0]].copy()
        unknown_row["cut"] = "Chipped"        # never seen in training

        transform = pipeline.named_steps["preprocess"].transform
        with pytest.warns(UserWarning, match="unknown categories"):
            unknown = transform(unknown_row)
        np.testing.assert_allclose(transform(baseline_row), unknown)


# ── the arithmetic the browser reproduces ─────────────────────────────────────

class TestExportedCoefficients:
    """The web page predicts from model.json instead of calling scikit-learn.

    That is only honest if the two agree, so reproduce the export's arithmetic
    here and compare it against the real pipeline. `web/scripts/check-predict.mjs`
    makes the same comparison from the JavaScript side.
    """

    @staticmethod
    def _vector(layout, row):
        """Build the feature vector by walking the exported layout, in order.

        Deliberately does not iterate `model["categorical"]`: these files are
        written with sorted keys, so that object's order is alphabetical and
        does not match the coefficient order.
        """
        vector = []
        for entry in layout:
            if entry["kind"] == "numeric":
                value = row[entry["column"]]
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    value = entry["median"]
                vector.append((value - entry["mean"]) / entry["scale"])
            else:
                vector.append(1.0 if str(row[entry["column"]]) == entry["category"] else 0.0)
        return np.array(vector)

    def test_model_json_reproduces_all_three_predictions(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        public = os.path.join(root, "web", "public")
        model_path = os.path.join(public, "model.json")
        fixture_path = os.path.join(public, "fixtures.json")
        if not (os.path.exists(model_path) and os.path.exists(fixture_path)):
            pytest.skip("artifacts not exported yet — run scripts/export_web_artifacts.py")

        with open(model_path, encoding="utf-8") as f:
            model = json.load(f)
        with open(fixture_path, encoding="utf-8") as f:
            fixtures = json.load(f)

        assert any(v is None for case in fixtures for v in case["input"].values()), (
            "no fixture exercises a missing measurement, so imputation is untested")

        regression = model["regression"]
        classification = model["classification"]

        for case in fixtures:
            # Each model standardizes with the statistics of its own training
            # split. Using one vector for both is the bug this catches.
            numbers = self._vector(regression["layout"], case["input"])
            classes = self._vector(classification["layout"], case["input"])
            assert len(numbers) == len(regression["columns"])
            assert len(classes) == len(classification["columns"])

            price = float(numbers @ regression["linear"]["coef"]
                          + regression["linear"]["intercept"])
            assert price == pytest.approx(case["linear"], rel=1e-9, abs=0)

            logged = float(numbers @ regression["log_target"]["coef"]
                           + regression["log_target"]["intercept"])
            assert np.expm1(logged) == pytest.approx(case["log_target"], rel=1e-9, abs=0)

            odds = float(classes @ classification["logistic"]["coef"]
                         + classification["logistic"]["intercept"])
            assert 1 / (1 + np.exp(-odds)) == pytest.approx(case["logistic"], rel=1e-9, abs=0)

    def test_the_two_models_really_do_have_different_scalers(self):
        """Guards the fix above: if these ever coincide, the test loses its teeth."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(root, "web", "public", "model.json")
        if not os.path.exists(model_path):
            pytest.skip("artifacts not exported yet — run scripts/export_web_artifacts.py")
        with open(model_path, encoding="utf-8") as f:
            model = json.load(f)

        def means(section):
            return [e["mean"] for e in model[section]["layout"] if e["kind"] == "numeric"]

        assert means("regression") != means("classification")


# ── the headline record the CI check depends on ───────────────────────────────

class TestRecordHeadline:
    def test_it_merges_rather_than_replaces(self, tmp_path, monkeypatch):
        target = tmp_path / "headline.json"
        monkeypatch.setattr(dp, "NOTEBOOK_NUMBERS", str(target))

        dp.record_headline("first", value=1.0)
        dp.record_headline("second", value=2.0)
        data = json.loads(target.read_text(encoding="utf-8"))

        assert set(data) == {"first", "second"}, (
            "running one notebook must not erase the other notebook's numbers")

    def test_numpy_scalars_survive_the_round_trip(self, tmp_path, monkeypatch):
        target = tmp_path / "headline.json"
        monkeypatch.setattr(dp, "NOTEBOOK_NUMBERS", str(target))

        dp.record_headline("section", count=np.int64(7), score=np.float64(0.5))
        data = json.loads(target.read_text(encoding="utf-8"))
        assert data["section"] == {"count": 7, "score": 0.5}
