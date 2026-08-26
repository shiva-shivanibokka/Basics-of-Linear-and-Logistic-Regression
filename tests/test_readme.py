"""Check the README's numbers against the repository that produced them.

Numbers can live in three places. In an assert, where they enforce themselves.
In generated output, where they are regenerated. Or in prose, which cannot
update itself — so any change that moves a metric silently falsifies every
sentence quoting it, and the asserts stay green while it happens.

This file drags the prose into the first category. It is deliberately literal:
each test pulls a number out of the README and compares it against the artifact
that produced it, so a stale sentence fails the build instead of misleading a
reader.
"""

import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUBLIC = os.path.join(ROOT, "web", "public")


@pytest.fixture(scope="module")
def readme():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def headline():
    path = os.path.join(PUBLIC, "headline.json")
    if not os.path.exists(path):
        pytest.skip("artifacts not exported yet — run scripts/export_web_artifacts.py")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def charts():
    path = os.path.join(PUBLIC, "charts.json")
    if not os.path.exists(path):
        pytest.skip("artifacts not exported yet — run scripts/export_web_artifacts.py")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def money(value: float) -> str:
    return f"${value:,.0f}"


class TestQuotedMetrics:
    def test_headline_regression_figures(self, readme, headline):
        log = headline["regression_log_target"]
        assert f"RMSE **{money(log['rmse'])}**" in readme
        assert f"R² **{log['r2']:.3f}**" in readme

    def test_results_table_matches_the_artifacts(self, readme, headline):
        rows = {
            "baseline": headline["regression_baseline"],
            "log": headline["regression_log_target"],
            "uncleaned": headline["regression_log_target_uncleaned"],
        }
        for name, stats in rows.items():
            assert money(stats["rmse"]) in readme, f"{name} RMSE {money(stats['rmse'])} not quoted"
            assert f"{stats['r2']:.3f}" in readme, f"{name} R² missing"

    def test_the_data_fix_is_worth_what_the_readme_says(self, readme, headline):
        saved = (headline["regression_log_target_uncleaned"]["rmse"]
                 - headline["regression_log_target"]["rmse"])
        assert f"worth {money(saved)} of RMSE" in readme, (
            f"the data fix is worth {money(saved)}, which the README should say")
        assert f"cut the better model's error by **{money(saved)}**" in readme

    def test_classification_metrics(self, readme, headline):
        probabilities = headline["classification_probabilities"]
        assert f"| Accuracy | {headline['classification']['accuracy']:.3f} |" in readme
        for metric in ("precision", "recall", "f1", "roc_auc", "log_loss"):
            assert f"| {probabilities[metric]:.3f} |" in readme, f"{metric} not quoted"

    def test_confusion_matrix(self, readme, headline):
        confusion = headline["confusion"]
        expected = (f"**TN {confusion['tn']} · FP {confusion['fp']} · "
                    f"FN {confusion['fn']} · TP {confusion['tp']}**")
        assert expected in readme

    def test_dataset_shape(self, readme, headline):
        dataset = headline["dataset"]
        assert f"{dataset['rows']:,}" in readme
        assert f"**{dataset['test_rows']:,}** test rows" in readme
        assert f"**{dataset['impossible_rows']} diamonds have a 0 mm" in readme

    def test_price_threshold(self, readme, headline):
        assert money(headline["classification"]["threshold"]) in readme


class TestLeakageClaims:
    def test_the_leak_table(self, readme, charts):
        leakage = charts["leakage"]
        target = leakage["target_leak"]
        assert f"| {target['correct'] * 100:.2f}% | {target['leaky'] * 100:.2f}% |" in readme
        inflation = (target["leaky"] - target["correct"]) * 100
        assert f"**+{inflation:.2f} pts**" in readme

    def test_the_small_sample_exception(self, readme, charts):
        worst = max(row["worst_gap"] for row in charts["leakage"]["by_size"])
        smallest = min(row["n"] for row in charts["leakage"]["by_size"])
        assert f"at {smallest} rows one resample gained {worst:.3f} R²" in readme

    def test_the_threshold_leak_is_reported_as_measured(self, readme, charts):
        threshold = charts["leakage"]["threshold"]
        identical = threshold["seeds_checked"] - threshold["seeds_where_medians_differ"]
        assert f"identical in {identical}/{threshold['seeds_checked']} splits" in readme


class TestStructuralClaims:
    def test_every_path_in_the_structure_block_exists(self, readme):
        block = re.search(r"## Project Structure\n+```(.*?)```", readme, re.S)
        assert block, "the structure block is missing"

        missing = []
        for line in block.group(1).splitlines():
            name = re.sub(r"^[│├└─\s]*", "", line).split("#")[0].strip().rstrip("/")
            if not name or " " in name or name == "Basics-of-Linear-and-Logistic-Regression":
                continue
            # An entry deeper in the tree is written relative to its parent
            # ("lib/predict.mjs" under "web/"), so try each top-level directory
            # as a prefix before calling it missing.
            candidates = [os.path.join(ROOT, name)]
            candidates += [os.path.join(ROOT, top, name)
                           for top in ("web", "scripts", "tests", ".github")]
            if not any(os.path.exists(candidate) for candidate in candidates):
                missing.append(name)
        assert not missing, f"named in the README but not in the repo: {missing}"

    def test_the_quoted_test_count_is_the_real_one(self, readme):
        """Counts this suite by collection, so it cannot drift from reality."""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-m", "pytest", os.path.join(ROOT, "tests"), "--collect-only", "-q"],
            capture_output=True, text=True, cwd=ROOT,
        )
        match = re.search(r"(\d+) tests? collected", result.stdout)
        assert match, f"could not count the suite: {result.stdout[-300:]}"
        count = int(match.group(1))
        assert f"**{count} tests**" in readme, f"the suite has {count} tests"
        assert f"# {count} tests" in readme, f"the quickstart should say {count} tests"

    def test_no_duplicate_headings(self, readme):
        headings = re.findall(r"^## .+$", readme, re.M)
        duplicates = {h for h in headings if headings.count(h) > 1}
        assert not duplicates, f"duplicated: {duplicates}"

    def test_the_demo_link_is_not_a_placeholder(self, readme):
        assert "<your-repo-url>" not in readme
        assert readme.count("basics-of-linear-and-logistic-regression-shiv-a.vercel.app") >= 2

    def test_the_byline_is_present(self, readme):
        assert "Built by Shivani Bokka" in readme

    def test_fixture_count_claimed_in_prose_matches_the_file(self, readme):
        path = os.path.join(PUBLIC, "fixtures.json")
        if not os.path.exists(path):
            pytest.skip("artifacts not exported yet")
        with open(path, encoding="utf-8") as f:
            fixtures = json.load(f)
        assert f"{len(fixtures)} real diamonds" in readme
