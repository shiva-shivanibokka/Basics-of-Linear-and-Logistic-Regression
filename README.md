# Linear & Logistic Regression — End-to-End Fundamentals

![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![Next.js](https://img.shields.io/badge/Next.js-15-black)
![Deployed on Vercel](https://img.shields.io/badge/deployed-Vercel-000)
![CI](https://github.com/shiva-shivanibokka/Basics-of-Linear-and-Logistic-Regression/actions/workflows/ci.yml/badge.svg)

> Two fully-reproducible notebooks that build linear and logistic regression the right way — leakage-free `Pipeline`s, honest evaluation, real interpretation — on the seaborn **diamonds** dataset, paired with an interactive playground that runs both fitted models **in the browser**.

**🔗 Live demo: [basics-of-linear-and-logistic-regression-shiv-a.vercel.app](https://basics-of-linear-and-logistic-regression-shiv-a.vercel.app)**

---

## Recruiter TL;DR

- **What it is:** paired notebooks implementing **linear regression** (predict a diamond's price) and **logistic regression** (predict whether it's above the median), end-to-end with production-style preprocessing — plus a **seven-panel web playground** where both trained models run client-side with no backend.
- **Hardest problem solved well:** shipping a *trained scikit-learn model* to a static page and proving it still agrees with scikit-learn. The fitted coefficients, scaler statistics and category vocabulary are exported to JSON and re-applied in JavaScript; CI re-predicts 26 real diamonds in the page's own code and fails the build if any answer drifts by more than 1e-9.
- **Most interesting finding:** the *data* mattered more than the *modelling*. Twenty diamonds record a physically impossible 0 mm dimension; handling them cut the better model's error by **$208**, against **$2** for the log-target transform the notebook was actually about.
- **Measured results (`random_state=42`, 10,788 held-out rows):** linear R² **0.953** / RMSE **$868** with the log-target model; logistic **97.6%** accuracy, **0.998** ROC-AUC.

---

## Overview / Motivation

Linear and logistic regression are the foundation of applied machine learning — and the place where most people quietly pick up bad habits (fitting the scaler on the whole dataset, encoding categories before splitting, reading accuracy off an imbalanced set, never looking at the raw numbers at all). This project demonstrates the fundamentals done *correctly*, with the reasoning made explicit, so it works both as a study reference and as a portfolio piece.

It deliberately keeps the model simple and puts the effort where it actually matters in practice: **the data check, the preprocessing pipeline, the train/test discipline, and the evaluation.** Those skills transfer to more complex models; a linear model with a leaky pipeline does not.

**Scope note (no redundancy):** the regularized, kernel, robust and probabilistic members of the family live in the companion repo **[Dive Deeper into Linear Models](https://github.com/shiva-shivanibokka/Dive-deeper-into-linear-models)**. This repo stays on the fundamentals.

---

## The Interactive Playground

Seven panels, every number computed by the same code the notebooks run:

| Panel | What you do | What it shows |
|---|---|---|
| **Price a diamond** | drag carat/depth/table/dimensions, pick cut, colour, clarity | both regressions and the classifier, live, plus the top contributing terms for *this* prediction |
| **Twenty impossible diamonds** | read the offending rows | the data-quality finding, and what fixing it was worth |
| **What leakage actually costs** | compare honest vs leaky training | three leaks priced on this dataset — the answer is not the one textbooks imply |
| **Fit and residuals** | toggle model and view | predicted-vs-actual and the residual fan that motivated the log transform |
| **Moving the threshold** | drag the decision threshold | confusion matrix, precision/recall/F1, and the matching point on the ROC curve |
| **What drives the price** | switch between the two models | coefficient bars, with the units and collinearity caveats that make them honest |
| **About** | — | how it was built and what it does not claim |

### How a trained model ends up running in a browser

A fitted linear model is a dot product, and a fitted logistic model is a dot product behind a sigmoid. So the exporter ships what the arithmetic needs — the per-column imputation medians, the training means and standard deviations, the one-hot vocabulary, and the coefficients — and the page does the multiplication itself. No inference server, no container, nothing to keep warm, and no demo that dies when a free tier lapses.

The risk in that trick is silent divergence: the page could keep answering confidently after drifting away from the model it claims to be. So the exporter also writes `fixtures.json` — 26 real diamonds with scikit-learn's exact predictions — and CI re-predicts them using **the page's own module** and fails if anything moves. Three real bugs were caught this way, all of which would have shipped a confident wrong price:

| Bug | Why it happened |
|---|---|
| One-hot block built transposed | artifacts are written with sorted keys, so the categorical object serializes `clarity, color, cut` while the coefficients are ordered `cut, color, clarity`. Fixed by exporting an explicit ordered `layout` instead of relying on key order. |
| Predictions off by half a cent | scaler statistics were rounded to 6 decimal places, then multiplied by coefficients in the thousands. Model parameters are now kept to 15 significant digits. |
| Classifier given the wrong scaler | the two notebooks split differently (the classifier stratifies), so they fit **different** scalers. One shared layout standardized inputs with the regression's statistics and applied the classifier's coefficients — wrong everywhere, badly wrong near probability 0 or 1. |

---

## What the audit found

This started as two clean-looking notebooks with committed outputs. Running everything end to end and checking each claim found the following.

| # | Finding | Why it mattered |
|---|---|---|
| 1 | **20 diamonds have a 0 mm length, width or depth** | Physically impossible — missing measurements stored as numbers. 19 were in the training split. Marking them missing cut log-target RMSE from **$1,076 → $868**. |
| 2 | **The pipeline's imputer never did anything** | The raw dataset has zero `NaN`, so `SimpleImputer` was pure ceremony — the README praised a step that could not fire. Finding #1 gives it real work. |
| 3 | **Coefficient charts were labelled with the wrong unit** | The axis read "dollars per standardized unit", but 14 of the top 15 bars are 0/1 dummies with no standard deviation. They are differences against the dropped baseline category. |
| 4 | **The confusion-matrix figure rendered under the wrong cell** | `disp.plot()` without `plt.show()` let the figure flush into the next cell that drew something, so the ROC cell showed two images and the confusion-matrix cell showed none — plus a stray `<ConfusionMatrixDisplay …>` repr in the committed output. |
| 5 | **`scikit-learn>=1.3` names a version this repo cannot install** | There is no 1.3.0 wheel for Python 3.12, which the README targets. Floor corrected to `>=1.3.1`. |
| 6 | **`x` carries a negative coefficient** | Not a bug — but presented without comment it reads as "longer diamonds are cheaper". Carat, x, y and z are near-collinear, so individual coefficients are unstable in sign. Now explained in both the notebook and the site. |
| 7 | **Unused imports in both notebooks** | `pathlib.Path` and `pandas` were imported and never referenced. Caught by pointing ruff at the `.ipynb` files, which is not the default habit. |
| 8 | **A truncated chart axis exaggerated a null result** | The leakage chart started its y-axis near the data, turning a 0.006 R² gap into a visibly shorter bar — on the one panel arguing you *cannot* see leakage in the score. Now zero-based, with the real gap printed. |

---

## What leakage actually costs here

The notebooks are careful about leakage. The honest question is what that care buys, so all three leaks were measured on identical held-out rows rather than asserted.

| Leak | Honest | Leaky | Inflation |
|---|---|---|---|
| Target (`price`) left in the features | 97.65% | 99.42% | **+1.78 pts** |
| Preprocessing fit on all rows (full dataset) | 0.9167 R² | 0.9167 R² | nothing measurable |
| Class threshold from every row's median | $2,401 | $2,401 | identical in 30/30 splits |

**The preprocessing leak everyone is taught to fear is worth nothing at this scale.** It only bites when data is scarce: at 100 rows one resample gained 0.086 R², because fitting the encoder on everything hands the model a category vocabulary it should not have had.

That is the argument for *structural* discipline rather than vigilance. If a leak moves the score by an amount you cannot see, the score cannot be how you detect it — so every transformation goes inside the `Pipeline`, where the correct behaviour is the default and the mistake becomes hard to make quietly.

---

## Architecture

Preprocessing and the model live inside one `Pipeline` object, so there is exactly one place transformations are defined and no way to fit them on the test set by accident.

```mermaid
flowchart LR
    A[diamonds<br/>53,940 rows] --> Z{data check<br/>20 impossible rows}
    Z --> B{train_test_split<br/>80 / 20}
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
    I --> K[export coefficients<br/>to web/public]
    K --> L[browser runs the model]
```

The alternative — transforming a dataframe and then splitting — is simpler to write but leaks test-set statistics into training. Wrapping everything in a `Pipeline` makes the correct behaviour the *default*: `.fit()` touches only training data, `.predict()` re-applies the learned transforms.

---

## How the numbers stay true

Nothing on the published page is typed in by hand, and nothing is taken on trust. The chain is verified in two hops, because either hop alone proves nothing:

```
notebooks ──► exporter        both notebooks call record_headline() where they compute a
                              metric; the exporter recomputes the same metrics and fails
                              the build if they disagree.

exporter  ──► web/public/     `--check` recomputes every artifact and compares it against
                              the committed file rather than overwriting it, so an
                              artifact left stale by an edit fails instead of shipping.
```

Both comparisons are numeric with a tolerance. A least-squares fit sums over 43,000 rows and BLAS thread counts move the last digits between a laptop and a CI runner; anything a reader could see is orders of magnitude larger than that. Exact equality would make the build fail for reasons nobody can act on, which is the fastest way to teach a team to ignore a red build.

---

## Tech Stack

| Library | Version | Purpose |
|---|---|---|
| Python | 3.12 | Core language |
| NumPy | ≥1.24 | Numerical operations |
| Pandas | ≥2.0 | Data loading & manipulation |
| seaborn | ≥0.12 | Bundled `diamonds` dataset + notebook plots |
| Scikit-Learn | ≥1.3.1 (developed on 1.8) | Pipelines, preprocessing, models, metrics |
| Matplotlib | ≥3.7 | Regression diagnostics, confusion matrix, ROC curve |
| Next.js / React | 15 / 19 | The playground — no charting library, no UI framework |

Exact pins are in [`requirements.txt`](requirements.txt) and [`requirements-dev.txt`](requirements-dev.txt).

---

## Skills Demonstrated

- **Supervised ML** — regression and binary classification from data prep through evaluation
- **Data quality as a first-class step** — finding impossible values before modelling, and measuring what fixing them is worth
- **Pipeline design** — `Pipeline` + `ColumnTransformer` with per-type transformers
- **Data-leakage prevention** — train-only fitting of imputers, scalers, encoders *and* the label threshold, with the cost of each leak measured rather than assumed
- **Model evaluation & metric selection** — choosing and interpreting the right metrics per task; treating the decision threshold as a choice, not a default
- **Model interpretation, honestly** — standardized coefficients, one-hot baselines, and the collinearity caveat
- **Training-to-serving handoff** — exporting fitted parameters and verifying the deployed arithmetic against the library
- **Reproducible analysis + CI** — fixed seeds, self-contained data, committed outputs, and a build that fails when any number drifts

---

## Getting Started

**Prerequisites:** Python 3.10+ (developed on 3.12), Node 20+ for the playground.

```bash
# 1. Clone
git clone https://github.com/shiva-shivanibokka/Basics-of-Linear-and-Logistic-Regression.git
cd Basics-of-Linear-and-Logistic-Regression

# 2. Notebooks
pip install -r requirements.txt
jupyter notebook          # open either notebook and Run All

# 3. Tests and artifacts
pip install -r requirements-dev.txt
pytest -q                                        # 30 tests
python scripts/export_web_artifacts.py --check   # verify the site's numbers

# 4. The playground
cd web
npm install
npm run check-predict     # the browser's arithmetic vs scikit-learn
npm run dev               # http://localhost:3000
```

No dataset download or configuration is needed — seaborn fetches `diamonds` on first use and caches it.

---

## Usage

The entire modelling workflow is one `Pipeline` (from `basic_linear_regression.ipynb`):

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

lin_reg_pipeline.fit(X_train, y_train)     # learns transforms + model on TRAIN only
y_pred = lin_reg_pipeline.predict(X_test)  # re-applies the same transforms to TEST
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
├── basic_linear_regression.ipynb     # Regression: price, residuals, coefficients, log-target
├── basic_logistic_regression.ipynb   # Classification: above/below median, full metric suite
├── diamonds_pipeline.py              # Shared loading + pipeline construction + record_headline
├── _notebook_headline.json           # What the notebooks computed, for CI to check against
├── scripts/
│   └── export_web_artifacts.py       # Computes every artifact; --check verifies the committed ones
├── tests/
│   └── test_pipeline.py              # Leakage discipline, encoding, exported-coefficient agreement
├── web/                              # Next.js playground
│   ├── app/                          # panels, hand-built SVG charts, palette
│   ├── lib/predict.mjs               # the model arithmetic the page and CI both run
│   ├── scripts/check-predict.mjs     # re-predicts the fixtures, fails on drift
│   └── public/                       # headline / model / charts / fixtures JSON
├── .github/workflows/ci.yml
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml                    # ruff + pytest configuration
└── LICENSE
```

---

## Testing

`pytest -q` runs **30 tests**, and they check claims rather than plumbing:

- the 20 impossible rows are really there, are marked missing, and nothing else in the frame moves
- the scaler's statistics match a train-only fit and provably do **not** match a train+test fit
- corrupting the test frame after fitting leaves the fitted coefficients bit-identical
- the classification threshold comes from the training median — verified on a fixture built so the two medians *disagree*, since on diamonds they coincide and a leaky implementation would pass by luck
- `drop="first"` removes exactly one level per column, and an unseen category is provably indistinguishable from the dropped baseline (the known ambiguity of pairing `drop` with `handle_unknown="ignore"`)
- the exported coefficients reproduce all three models' predictions to 1e-9, including the imputation branch
- the two models really do carry different scalers, so the test above cannot pass vacuously

CI additionally lints (ruff, pinned), executes both notebooks, checks that no cell errored — `nbconvert` exits 0 even when a display fails, so the exit code is not enough — and verifies the site's numbers against them.

---

## Deployment

**Deployed on Vercel**, git-connected: [basics-of-linear-and-logistic-regression-shiv-a.vercel.app](https://basics-of-linear-and-logistic-regression-shiv-a.vercel.app)

The site is fully static. Both models run client-side from exported coefficients, so there is no API to host, no cold start, and nothing that stops working when a free tier lapses. Pushing to `main` redeploys.

---

## Impact / Results

All numbers below come from the committed notebooks, 80/20 split, `random_state=42`, **10,788** test rows. They are reproducible, and CI re-checks them.

### Linear Regression — predicting `price`

| Model | R² | RMSE |
|---|---|---|
| Baseline `LinearRegression` | 0.919 | $1,133 |
| **+ log-target transform** | **0.953** | **$868** |
| log-target, before the data fix | 0.927 | $1,076 |

The residual plot on the baseline fans out for expensive diamonds. Modelling `log(price)` addresses that — but note the third row: **handling the 20 impossible diamonds was worth $208 of RMSE, and the modelling change everyone writes about was worth $2.** Dropping those rows entirely scores marginally better again ($862); imputing them was chosen because a served model still has to answer for a diamond with a missing measurement.

### Logistic Regression — predicting `HighPrice` (above the training median, $2,401)

| Metric | Value |
|---|---|
| Accuracy | 0.976 |
| Precision | 0.978 |
| Recall | 0.975 |
| F1 Score | 0.976 |
| ROC-AUC | 0.998 |
| Log Loss | 0.059 |

Confusion matrix (test set): **TN 5279 · FP 118 · FN 136 · TP 5255** — near-symmetric, consistent with the balanced median split.

---

## What this does not claim

- A single 80/20 split, not cross-validation, so every figure carries sampling noise that is not reported.
- The models are deliberately plain — no regularization, no tuning, no feature engineering beyond encoding.
- `diamonds` is a clean, generous dataset. Results here are not evidence about harder ones.
- The log-target model predicts the *median* price rather than the mean, because exponentiating a mean-of-logs is not a mean.
- Median-imputing a 1.14-carat diamond's dimensions describes a stone that could not exist, and the two regressions disagree by ~6× on exactly that row. The data fix is an improvement, not a repair.

---

## Roadmap / Future Work

- **Cross-validation** — replace the single split with `cross_val_score` for stable estimates and error bars on every figure the site shows.
- **Regularization comparison** — Ridge / Lasso vs plain OLS, to introduce the bias–variance tradeoff (and to stabilise those collinear size coefficients).
- **Ordinal encoding for `cut` and `clarity`** — they are genuinely ordered grades currently treated as unordered categories.
- **Prediction intervals** — the page shows a point estimate where an interval would be more honest.

---

## License

Released under the [MIT License](LICENSE).

---

*Built by Shivani Bokka — strong fundamentals → strong ML engineers.*
