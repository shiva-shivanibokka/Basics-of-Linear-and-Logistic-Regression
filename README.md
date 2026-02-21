#  Linear & Logistic Regression — Complete End-to-End Guide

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

#  Overview

This guide demonstrates:

- Clean ML workflow using `Pipeline`
- Separate preprocessing for numeric and categorical features
- Proper train-test splitting
- Regression and classification evaluation
- Visualization of performance
- Probability-based interpretation of classifiers

All transformations are handled safely using Scikit-Learn’s `Pipeline` and `ColumnTransformer`.

---
#  Dataset: House Prices – Advanced Regression Techniques

This project uses the **House Prices – Advanced Regression Techniques** dataset from Kaggle.

🔗 Dataset Link:  
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

The dataset contains residential home sales data from Ames, Iowa.

It is designed to challenge participants to predict house sale prices using a wide range of explanatory variables.

The target variable is: **SalePrice** → The final sale price of the house (continuous variable)

---

#  Using SalePrice for Logistic Regression

The original dataset is designed for regression, where:

SalePrice → Continuous target variable (house price in dollars)

However, Logistic Regression requires a **binary classification target**.

To convert this into a classification problem, we transform SalePrice into a binary label.

---

##  Step 1: Compute the Median Sale Price

We calculate the median value of SalePrice across the dataset.

The median acts as a threshold to separate "high-priced" and "lower-priced" houses.

---

##  Step 2: Create a Binary Target Variable

We create a new column:

HighPrice = 1 if SalePrice > median  
HighPrice = 0 if SalePrice ≤ median  

This converts the continuous regression problem into a binary classification problem.

---

##  What This Means

Instead of predicting the exact house price, the model now answers:

> "Is this house priced above the median?"

This allows us to apply Logistic Regression to:

- Predict probabilities  
- Classify houses into two groups  
- Evaluate using classification metrics like:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC-AUC
  - Log Loss

---

##  Why Use the Median?

- It creates a balanced split between classes
- It avoids bias toward extreme values
- It makes interpretation simple and intuitive

This approach demonstrates how a regression dataset can be adapted for classification tasks.


---

##  Dataset Characteristics

- 1,400+ training examples  
- 70+ features  
- Mix of:
  - Numerical variables (e.g., LotArea, YearBuilt)
  - Categorical variables (e.g., Neighborhood, HouseStyle)
- Contains missing values
- Requires preprocessing before modeling

---

##  Why This Dataset?

This dataset is ideal for learning because it:

- Includes both numeric and categorical features  
- Requires proper data cleaning and preprocessing  
- Demonstrates real-world data challenges  
- Can be used for both:
  - Regression (predicting SalePrice)
  - Classification (e.g., above/below median price)

It is widely used in machine learning education and competitions.

---

##  Project Usage

In this project:

- **Linear Regression** is used to predict SalePrice directly.
- **Logistic Regression** is used to classify houses as:
  - 1 → Above median price
  - 0 → Median or below

This makes the dataset suitable for demonstrating both regression and classification workflows.

---
---

#  Linear Regression

## What is Linear Regression?

Linear Regression is a supervised learning algorithm used to predict **continuous values**.

Example:
- Predicting house prices

It assumes a **linear relationship** between features and the target variable.

---

## Mathematical Objective

Linear Regression minimizes:

### Sum of Squared Errors (SSE)

SSE = Σ (y - ŷ)²

Where:
- y = actual value  
- ŷ = predicted value  

The model finds coefficients that minimize this error.

---

## Linear Regression Workflow

1. Define target and features  
2. Identify numeric and categorical columns  
3. Build preprocessing pipelines  
4. Combine using ColumnTransformer  
5. Create full pipeline with LinearRegression()  
6. Train using `.fit()`  
7. Predict using `.predict()`  
8. Evaluate using R² and RMSE  

---

## Linear Regression Evaluation Metrics

### R² (Coefficient of Determination)

Measures how much variance in the target is explained by the model.

- Range: 0 to 1  
- Closer to 1 → better model  

---

### RMSE (Root Mean Squared Error)

RMSE = √(1/n Σ (y - ŷ)²)

- Measures average prediction error  
- Same unit as the target variable  
- Lower is better  

---

#  Logistic Regression

## What is Logistic Regression?

Logistic Regression is used for **binary classification**.

Instead of predicting a continuous value, it predicts:

- 0 or 1  
- Probability of belonging to class 1  

---

## The Sigmoid Function

Logistic Regression uses the sigmoid function:

σ(z) = 1 / (1 + e^(-z))

It converts linear output into a probability between 0 and 1.

---

## Optimization Objective

Logistic Regression minimizes:

### Log Loss (Cross-Entropy Loss)

Loss = -[ y log(p) + (1 - y) log(1 - p) ]

Where:
- y = true label (0 or 1)
- p = predicted probability of class 1

Log loss heavily penalizes confident but incorrect predictions.

---

## Logistic Regression Workflow

1. Convert continuous target into binary label  
2. Perform stratified train-test split  
3. Preprocess numeric and categorical features  
4. Train using `LogisticRegression()`  
5. Predict class labels  
6. Predict probabilities  
7. Evaluate performance  

---

#  Data Preprocessing

## Why Preprocessing Is Important

- Models cannot handle missing values  
- Features must be numeric  
- Scaling improves optimization  
- Prevents bias from large feature magnitudes  

---

## Numeric Pipeline

- Median imputation  
- Standard scaling (mean = 0, std = 1)

---

## Categorical Pipeline

- Most frequent imputation  
- One-hot encoding  
- Drop first category (avoid multicollinearity)  
- Ignore unseen categories safely  

---

## ColumnTransformer

Applies:
- Numeric pipeline → numeric columns  
- Categorical pipeline → categorical columns  

Ensures proper and organized preprocessing.

---

#  Train-Test Split

Data is split into:

- 80% Training  
- 20% Testing  

For classification:
- Stratified split preserves class balance  

Important:

Preprocessing is learned **only from the training data** and automatically applied to the test data through the Pipeline.

This prevents **data leakage**.

---

#  Classification Evaluation Metrics

## Accuracy

Accuracy = Correct Predictions / Total Predictions

Measures overall correctness.

---

## Confusion Matrix

Breaks predictions into:

- True Positives (TP)  
- True Negatives (TN)  
- False Positives (FP)  
- False Negatives (FN)  

Helps understand exactly where the model is making mistakes.

---

## Precision

Precision = TP / (TP + FP)

Out of predicted positives, how many were correct?

---

## Recall

Recall = TP / (TP + FN)

Out of actual positives, how many were correctly detected?

---

## F1 Score

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Balances precision and recall.

---

## ROC Curve

Plots:

- False Positive Rate (FPR)
- True Positive Rate (TPR)

Across all classification thresholds.

---

## AUC (Area Under Curve)

Measures the model’s ability to separate classes.

- 1.0 → Perfect  
- 0.5 → Random guessing  

AUC represents the probability that a randomly chosen positive example is ranked higher than a randomly chosen negative example.

---

## Log Loss

Measures the quality of predicted probabilities.

Lower log loss → better calibrated probability predictions.

Logistic Regression directly minimizes log loss during training.

---

#  Pipeline Architecture

Using Scikit-Learn `Pipeline` ensures:

- Preprocessing and model are bundled together  
- No manual transformation of test data  
- Safe, reproducible workflow  
- Prevention of data leakage  

Pipeline Flow:

Raw Data  
→ ColumnTransformer  
→ Model (Linear / Logistic)  
→ Prediction  
→ Evaluation  

---

#  Key Takeaways

- Linear Regression → Continuous prediction  
- Logistic Regression → Probability-based classification  
- Always use Pipelines  
- Always split data properly  
- Evaluate beyond accuracy  
- Strong fundamentals build strong ML intuition  

---

#  Tech Stack

- Python  
- NumPy  
- Pandas  
- Scikit-Learn  
- Matplotlib  

---

Strong fundamentals → Strong ML engineers.
