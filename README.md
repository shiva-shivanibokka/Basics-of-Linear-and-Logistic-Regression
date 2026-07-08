# Linear & Logistic Regression — Complete End-to-End Guide

This project provides a structured, end-to-end implementation of **Linear Regression** and **Logistic Regression** using Scikit-Learn Pipelines.

The goal is not just to run models, but to deeply understand:

- The theory behind each algorithm
- Proper preprocessing techniques
- Safe train-test separation
- Model evaluation metrics
- Avoiding data leakage
- Interpreting results correctly

These models form the foundation of Machine Learning. Mastering them makes advanced models much easier to understand.

---

# Overview

This project contains two notebooks:

| Notebook | Task | Target Variable | Model |
|---|---|---|---|
| `basic_linear_regression.ipynb` | Regression | `SalePrice` (continuous) | `LinearRegression()` |
| `basic_logistic_regression.ipynb` | Binary Classification | `HighPrice` (0 or 1) | `LogisticRegression(max_iter=2000)` |

Both notebooks demonstrate:

- Clean ML workflow using `Pipeline`
- Separate preprocessing for numeric and categorical features
- Proper train-test splitting before any preprocessing is applied
- Evaluation using metrics appropriate to the task
- Visualization of performance (logistic regression notebook)
- Probability-based interpretation of classifiers (logistic regression notebook)

All transformations are handled safely using Scikit-Learn's `Pipeline` and `ColumnTransformer`.

---

# Setup

1. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
2. **Get the data:** download `train.csv` from the [Kaggle competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) and place it at `data/train.csv` next to the notebooks. (The dataset is not committed — it is covered by Kaggle's competition rules.)
3. **Run:** open either notebook in Jupyter and run all cells top to bottom.

> Running on Google Colab instead? Each notebook's data-loading cell has the two commented `drive.mount` lines — uncomment them and point `data_path` at your Drive location.

> **Reproducing the numbers:** the notebooks are committed without cell outputs. Run all cells to regenerate the metrics and plots. Exact values may vary by a hair from those quoted below depending on your Scikit-Learn version.

---

# Dataset: House Prices – Advanced Regression Techniques

This project uses the **House Prices – Advanced Regression Techniques** dataset from Kaggle.

Dataset link:
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

The dataset contains residential home sales data from Ames, Iowa. It is designed to challenge participants to predict house sale prices using a wide range of explanatory variables.

The original target variable is: **SalePrice** — the final sale price of the house (continuous variable).

## Dataset Characteristics

- **1,460 training examples**
- **~79 model features** (36 numeric + ~43 categorical, after dropping the target `SalePrice` and the non-predictive `Id` column)
- Mix of:
  - Numerical variables (e.g., `LotArea`, `YearBuilt`, `GrLivArea`, `GarageArea`)
  - Categorical variables (e.g., `Neighborhood`, `HouseStyle`, `ExterQual`, `Foundation`)
- Contains missing values throughout — requires imputation before modeling
- Requires encoding of categorical variables before modeling

## Why This Dataset?

This dataset is ideal for learning because it:

- Includes both numeric and categorical features, requiring a real preprocessing pipeline
- Has missing values that must be handled thoughtfully (different strategies for different column types)
- Can be used for both regression (predicting `SalePrice`) and classification (e.g., above/below median)
- Is widely used in ML education and competitions, making it easy to compare results

---

# Using SalePrice for Logistic Regression

The original dataset is designed for regression, where `SalePrice` is a continuous target.

However, Logistic Regression requires a **binary classification target**.

To adapt the dataset for classification, the logistic regression notebook transforms `SalePrice` into a binary label:

## Step 1 — Compute the Median Sale Price

The median value of `SalePrice` is computed from the **training set only** (after the train/test split) and used as the threshold to split houses into two groups. Computing it on the full dataset would let the test rows influence the cutoff — a subtle form of data leakage — so the threshold is learned only from training prices.

## Step 2 — Create a Binary Target Variable

A new column is created:

```
HighPrice = 1  if SalePrice > median
HighPrice = 0  if SalePrice <= median
```

This converts the continuous regression problem into a binary classification problem.

## What This Means

Instead of predicting the exact sale price, the model answers:

> "Is this house priced above the median?"

## Why Use the Median?

- It creates a naturally balanced split between classes (~50% positive, ~50% negative)
- It avoids bias introduced by extreme outlier prices
- It makes the threshold intuitive and interpretable

---

# Linear Regression

## What is Linear Regression?

Linear Regression is a supervised learning algorithm used to predict **continuous values**.

In this project it predicts `SalePrice` — the final sale price of a house in dollars.

It assumes a **linear relationship** between the input features and the target variable, modeled by:

```
y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

Where:

- `y` = predicted house price
- `x₁, x₂, ..., xₙ` = input features
- `β₀` = intercept
- `β₁, ..., βₙ` = learned coefficients (one per feature)

Each coefficient represents how much the target changes for a one-unit change in the corresponding feature, holding all others constant.

## How the Model Learns — OLS

Linear Regression uses **Ordinary Least Squares (OLS)** to find the best-fitting line by minimizing the **Sum of Squared Errors (SSE)**:

```
SSE = Σ (y_true - y_predicted)²
```

Squaring the errors:
- Prevents positive and negative errors from canceling each other out
- Penalizes larger errors more heavily than small ones

## Key Assumptions

1. **Linearity** — The relationship between features and target is linear
2. **Independence** — Observations are independent of each other
3. **Homoscedasticity** — Residuals have constant variance across all predictions
4. **No perfect multicollinearity** — Features should not be exact linear combinations of each other
5. **Normality of residuals** — Important for statistical inference and confidence intervals

## Why Preprocessing Is Critical

Linear Regression is sensitive to:

- **Missing values** — The algorithm cannot handle NaN inputs
- **Feature scale** — Features on very different scales can distort coefficient magnitudes
- **Multicollinearity** — Correlated features can make coefficients unstable
- **Non-numeric features** — Categorical variables must be encoded before the model can use them

## Linear Regression Workflow (Step-by-Step)

1. **Define target and features** — `y_reg = df["SalePrice"]`, `X_reg = df.drop(columns=["SalePrice", "Id"])` (`Id` is a row identifier with no predictive value)
2. **Identify column types** — Numeric vs. categorical using `select_dtypes`
3. **Train/test split** — 80% training / 20% testing, `random_state=42` (no stratification for regression)
4. **Build numeric pipeline** — `SimpleImputer(strategy="median")` → `StandardScaler()`
5. **Build categorical pipeline** — `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(drop="first", handle_unknown="ignore")`
6. **Combine with ColumnTransformer** — Routes each column type to its appropriate pipeline
7. **Build full pipeline** — `ColumnTransformer` → `LinearRegression()`
8. **Fit on training data** — `lin_reg_pipeline.fit(X_train, y_train)`
9. **Predict on test data** — `lin_reg_pipeline.predict(X_test)`
10. **Evaluate** — R² and RMSE

## Linear Regression Evaluation Metrics

### R² (Coefficient of Determination)

Measures the proportion of variance in the target that is explained by the model.

- Range: 0 to 1
- 1.0 → model explains all variance (perfect fit)
- 0.0 → model explains none of the variance (no better than predicting the mean)

**Result on this dataset: R² = 0.686**

This means the model explains ~68.6% of the variance in house sale prices.

### RMSE (Root Mean Squared Error)

```
RMSE = sqrt( (1/n) * Σ (y_true - y_predicted)² )
```

- Measures average prediction error in the same unit as the target variable (dollars)
- Lower is better
- Penalizes large errors more than small ones

**Result on this dataset: RMSE = $49,047**

On average, the model's predicted sale price is off by approximately $49,047.

---

# Logistic Regression

## What is Logistic Regression?

Logistic Regression is a supervised learning algorithm used for **binary classification**.

Instead of predicting a continuous value, it predicts the **probability** that an observation belongs to class 1.

In this project it predicts `HighPrice` — whether a house's sale price is above the median.

## The Sigmoid Function

Logistic Regression passes the linear combination of features through the **sigmoid (logistic) function**:

```
P(y=1 | X) = 1 / (1 + e^-(β₀ + β₁x₁ + ... + βₙxₙ))
```

The sigmoid function transforms any real-valued number into a value between 0 and 1, making it suitable for modeling probabilities.

The output is interpreted as:
- Probability ≥ 0.5 → predicted class **1** (above median)
- Probability < 0.5 → predicted class **0** (median or below)

## The Log-Odds (Logit) Transformation

Logistic Regression models the **log-odds** of the outcome as a linear function of the features:

```
log(p / (1 - p)) = β₀ + β₁x₁ + ... + βₙxₙ
```

This is called the **logit transformation**. It allows the model to stay linear in its parameters while producing probability outputs bounded between 0 and 1.

## How the Model Learns — Log Loss

Logistic Regression does **not** minimize squared error. Instead, it minimizes **Log Loss (Cross-Entropy Loss)**:

```
Loss = -Σ [ y * log(p) + (1 - y) * log(1 - p) ]
```

Where:
- `y` = true label (0 or 1)
- `p` = predicted probability of class 1

Log loss:
- Rewards confident and correct predictions
- Heavily penalizes confident but wrong predictions
- Is directly optimized during training via gradient descent

## Key Assumptions

1. **Linearity in log-odds** — The relationship between features and the log-odds of the outcome is linear
2. **Independence** — Observations are independent
3. **No perfect multicollinearity** — Correlated features can destabilize coefficient estimation
4. **Large sample size** — Logistic Regression needs sufficient data to estimate stable coefficients

## Why `max_iter=2000`?

The default `max_iter=100` is often insufficient for datasets with many features. With ~80 features and a large one-hot encoded feature space, the solver requires more iterations to converge. Setting `max_iter=2000` ensures convergence without triggering a `ConvergenceWarning`.

## Logistic Regression Workflow (Step-by-Step)

1. **Define features** — `X_clf = df.drop(columns=["SalePrice", "Id"])`; keep continuous `SalePrice` aside for thresholding
2. **Stratified train/test split** — 80/20, `random_state=42`, stratified on a provisional median split to keep class balance
3. **Create binary target from the training median** — `threshold = price_train.median()`, then `y_train = (price_train > threshold)`, `y_test = (price_test > threshold)` (threshold learned from training data only — no leakage)
4. **Identify column types** — Numeric vs. categorical using `select_dtypes`
5. **Build numeric pipeline** — `SimpleImputer(strategy="median")` → `StandardScaler()`
6. **Build categorical pipeline** — `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(drop="first", handle_unknown="ignore")`
7. **Combine with ColumnTransformer** — Routes each column type to its appropriate pipeline
8. **Build full pipeline** — `ColumnTransformer` → `LogisticRegression(max_iter=2000)`
9. **Fit on training data** — `log_pipe.fit(X_train, y_train)`
10. **Predict class labels** — `log_pipe.predict(X_test)`
11. **Evaluate — Accuracy & Classification Report**
12. **Evaluate — Confusion Matrix** (plotted with `ConfusionMatrixDisplay`)
13. **Evaluate — ROC Curve & AUC** (plotted with `matplotlib`)
14. **Evaluate — Precision, Recall, F1** (computed individually)
15. **Evaluate — Log Loss**

---

# Data Preprocessing

## Why Preprocessing Is Important

Raw data cannot be fed directly into machine learning models:

- Models cannot handle missing values (`NaN`)
- All features must be numeric; categorical variables must be encoded
- Feature scaling prevents large-magnitude features from dominating
- Preprocessing must be learned from training data only — applying it to the full dataset before splitting causes data leakage

## Numeric Pipeline

Applied to all numeric columns (36 features):

1. **`SimpleImputer(strategy="median")`** — Fills missing values with the median. Median is preferred over mean because it is robust to outliers.
2. **`StandardScaler()`** — Standardizes each feature to have mean = 0 and standard deviation = 1. Required because Linear and Logistic Regression are both sensitive to feature scale.

## Categorical Pipeline

Applied to all categorical (object-type) columns (~43 features):

1. **`SimpleImputer(strategy="most_frequent")`** — Fills missing values with the most frequent category in that column.
2. **`OneHotEncoder(drop="first", handle_unknown="ignore")`**
   - Converts each category into a set of binary columns
   - `drop="first"` drops the first dummy column per feature to avoid multicollinearity (the dummy variable trap)
   - `handle_unknown="ignore"` encodes unseen categories in the test set as all zeros instead of raising an error

## ColumnTransformer

`ColumnTransformer` applies different pipelines to different column types simultaneously:

```python
ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
], remainder="drop")
```

- Numeric columns → numeric pipeline
- Categorical columns → categorical pipeline
- `remainder="drop"` discards any columns not explicitly specified

---

# Train-Test Split

Data is split **before** any preprocessing is applied:

- **80% Training set** — used to fit the model and all preprocessing transformers
- **20% Test set** — used only for final evaluation

This gives a test set of **292 samples** (from 1,460 total).

For **regression** (linear): standard split, no stratification needed.

For **classification** (logistic): **stratified split** ensures both training and test sets maintain the same proportion of class 0 and class 1 labels. The stratification label is a provisional median split used only to balance the split; the actual `HighPrice` label the model learns is derived afterward from the **training** median to avoid leakage.

## Why Split Before Preprocessing?

Fitting preprocessing (e.g., computing the median, learning categories) on the full dataset and then splitting would leak information about the test set into the training process. This inflates performance metrics and creates a model that would perform worse on truly new data.

Using `Pipeline`, the preprocessor is:
- **Fit** only on `X_train` during `.fit()`
- **Applied** (transform only) to `X_test` during `.predict()`

This guarantees no data leakage.

---

# Classification Evaluation Metrics

The logistic regression notebook evaluates the model using six distinct methods:

## 1. Accuracy

```
Accuracy = Correct Predictions / Total Predictions
```

Measures the overall fraction of correct predictions. Reliable when classes are balanced.

**Result: 90.4%**

## 2. Confusion Matrix

Breaks predictions into four categories:

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | True Negative (TN) = 132 | False Positive (FP) = 14 |
| **Actual 1** | False Negative (FN) = 14 | True Positive (TP) = 132 |

- **True Positive (TP)**: Correctly predicted as high price
- **True Negative (TN)**: Correctly predicted as not high price
- **False Positive (FP)**: Predicted high price but was not (Type I error)
- **False Negative (FN)**: Predicted not high price but was (Type II error)

The confusion matrix is plotted using `ConfusionMatrixDisplay` from Scikit-Learn.

## 3. Precision

```
Precision = TP / (TP + FP)
```

Out of all predicted positives, how many were actually positive?

**Result: 0.904**

## 4. Recall

```
Recall = TP / (TP + FN)
```

Out of all actual positives, how many did the model correctly identify?

**Result: 0.904**

## 5. F1 Score

```
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

The harmonic mean of precision and recall. Balances both metrics and is useful when the cost of false positives and false negatives differs.

**Result: 0.904**

## 6. ROC Curve & AUC

The **ROC (Receiver Operating Characteristic) Curve** plots:
- False Positive Rate (FPR) on the x-axis
- True Positive Rate (TPR) on the y-axis

...across all possible classification thresholds from 0 to 1.

**AUC (Area Under the Curve)** summarizes the ROC curve as a single number:
- 1.0 → perfect classifier
- 0.5 → no better than random guessing

AUC represents the probability that the model ranks a random positive example higher than a random negative example.

**Result: ROC-AUC = 0.972**

The ROC curve is plotted using `matplotlib`.

## 7. Log Loss

```
Log Loss = -(1/n) * Σ [ y * log(p) + (1 - y) * log(1 - p) ]
```

Measures how well-calibrated the predicted probabilities are. Lower log loss means the model produces more confident and correct probability estimates.

Logistic Regression directly minimizes log loss during training.

**Result: Log Loss = 0.229**

---

# Pipeline Architecture

Using Scikit-Learn `Pipeline` bundles preprocessing and the model into a single object, ensuring:

- No manual transformation of test data
- No risk of applying the wrong transformation parameters
- Reproducible, production-ready workflows
- Prevention of data leakage

**Pipeline Flow:**

```
Raw Data (X_train / X_test)
    |
    v
ColumnTransformer
    |--- Numeric columns  --> SimpleImputer(median) --> StandardScaler()
    |--- Categorical cols --> SimpleImputer(most_frequent) --> OneHotEncoder(drop="first")
    |
    v
Transformed Feature Matrix
    |
    v
Model (LinearRegression / LogisticRegression(max_iter=2000))
    |
    v
Predictions --> Evaluation
```

---

# Results Summary

## Linear Regression

| Metric | Value |
|---|---|
| R² | 0.686 |
| RMSE | $49,047 |

The model explains ~69% of the variance in sale prices. The average prediction error is approximately $49,000, which is meaningful on a dataset where prices range widely. This is a solid baseline for a single linear model with no feature engineering.

## Logistic Regression

| Metric | Value |
|---|---|
| Accuracy | 90.4% |
| Precision | 0.904 |
| Recall | 0.904 |
| F1 Score | 0.904 |
| ROC-AUC | 0.972 |
| Log Loss | 0.229 |

The model correctly classifies 90.4% of houses as above or below median price. The symmetric confusion matrix (132 TP, 132 TN, 14 FP, 14 FN) shows the model performs equally well on both classes. The ROC-AUC of 0.972 indicates strong class separation ability.

---

# Key Takeaways

- **Linear Regression** predicts continuous values; optimizes by minimizing Sum of Squared Errors
- **Logistic Regression** predicts probabilities for binary classification; optimizes by minimizing Log Loss
- Always split data **before** fitting any preprocessor — the Pipeline enforces this automatically
- Use **stratified splits** for classification to preserve class balance in both sets
- Use `max_iter=2000` for Logistic Regression when the feature space is large
- Evaluate regression with R² and RMSE; evaluate classification with multiple metrics — accuracy alone is not enough
- Matplotlib is used in the logistic regression notebook to visualize the confusion matrix and ROC curve; the linear regression notebook reports metrics numerically only
- Strong preprocessing fundamentals transfer directly to more complex models

---

# Tech Stack

| Library | Purpose |
|---|---|
| Python | Core language |
| NumPy | Numerical operations, array handling |
| Pandas | Data loading and manipulation |
| Scikit-Learn | Preprocessing, pipelines, models, evaluation metrics |
| Matplotlib | Visualization (confusion matrix, ROC curve) — logistic regression notebook only |

---

Strong fundamentals → Strong ML engineers.
