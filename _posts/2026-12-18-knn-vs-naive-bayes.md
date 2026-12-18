---
layout: post
title: "K-NN vs. Naive Bayes: Solving Classification Problems Step-by-Step in Math and Python"
date: 2026-12-18
categories: [Machine Learning, Classification]
tags: [knn, naive-bayes, classification, python, scikit-learn]
---

When tackling a **Classification** problem—such as predicting whether a movie is *Action* or *Comedy*, or whether a customer will *Buy* a product—two classic algorithms often serve as starting points: **K-Nearest Neighbors (K-NN)** and **Naive Bayes**.

Although both solve the same type of problem, they think about data completely differently. K-NN relies on **geometric distance**, while Naive Bayes relies on **probability**. In this guide, we will solve a classification problem by hand using both methods and implement them in Python.

---

## 1. K-Nearest Neighbors (K-NN)

**K-NN** is a "lazy learning" algorithm. It does not build a complex mathematical formula during training; instead, it memorizes the dataset and classifies new data points based on the majority vote of their **K** closest neighbors.

To measure "closeness" between two points `(x₁, y₁)` and `(x₂, y₂)`, K-NN typically uses **Euclidean Distance**:

> **Distance = √[ (x₂ - x₁)² + (y₂ - y₁)² ]**

### Hand Calculation: Predicting Movie Genre
Suppose we classify movies based on two features: **IMDb Rating** and **Duration (in hours)**. We want to classify a new movie: **Rating = 7.4, Duration = 1.4 hours** using **K = 3**.

| Movie | IMDb Rating (x) | Duration (y) | Genre |
|---|---|---|---|
| Movie A | 8.0 | 1.6 | Action |
| Movie B | 6.2 | 1.5 | Comedy |
| Movie C | 7.2 | 1.2 | Comedy |
| Movie D | 8.5 | 1.8 | Action |

#### Step 1: Calculate Euclidean Distance to Each Movie
1. **Distance to Movie A (8.0, 1.6):**
   `√[ (7.4 - 8.0)² + (1.4 - 1.6)² ] = √[ (-0.6)² + (-0.2)² ] = √(0.36 + 0.04) = √0.40 = 0.63`
2. **Distance to Movie B (6.2, 1.5):**
   `√[ (7.4 - 6.2)² + (1.4 - 1.5)² ] = √[ (1.2)² + (-0.1)² ] = √(1.44 + 0.01) = √1.45 = 1.20`
3. **Distance to Movie C (7.2, 1.2):**
   `√[ (7.4 - 7.2)² + (1.4 - 1.2)² ] = √[ (0.2)² + (0.2)² ] = √(0.04 + 0.04) = √0.08 = 0.28`
4. **Distance to Movie D (8.5, 1.8):**
   `√[ (7.4 - 8.5)² + (1.4 - 1.8)² ] = √[ (-1.1)² + (-0.4)² ] = √(1.21 + 0.16) = √1.37 = 1.17`

#### Step 2: Pick the K = 3 Closest Neighbors
Ranking the distances from smallest to largest:
1. **Movie C:** `0.28` → **Comedy**
2. **Movie A:** `0.63` → **Action**
3. **Movie D:** `1.17` → **Action**

#### Step 3: Majority Vote
Among the 3 nearest neighbors, we have **2 Action** and **1 Comedy**. Therefore, K-NN classifies the new movie as **Action**.

---

## 2. Naive Bayes Classifier

**Naive Bayes** is a probabilistic classifier based on **Bayes' Theorem**. It assumes that all features are independent of each other (hence "naive") and calculates the probability of each class given the input features:

> **P(Class | Features) = [ P(Features | Class) × P(Class) ] / P(Features)**

### Hand Calculation: Predicting Customer Purchase
Suppose we want to predict whether a customer will **Buy a Computer (Yes/No)** if they are **Age = Youth** and **Income = Medium**. From our training data of **14 customers** (9 Yes, 5 No), we have the following probabilities:

* **Prior Probabilities:**
  * `P(Yes) = 9 / 14 = 0.643`
  * `P(No) = 5 / 14 = 0.357`

* **Conditional Probabilities (Likelihoods):**
  * `P(Youth | Yes) = 2 / 9 = 0.222`  |  `P(Youth | No) = 3 / 5 = 0.600`
  * `P(Medium | Yes) = 4 / 9 = 0.444`  |  `P(Medium | No) = 2 / 5 = 0.400`

#### Step 1: Calculate Score for "Yes"
`Score(Yes) = P(Youth | Yes) × P(Medium | Yes) × P(Yes)`
`Score(Yes) = 0.222 × 0.444 × 0.643 = 0.0634`

#### Step 2: Calculate Score for "No"
`Score(No) = P(Youth | No) × P(Medium | No) × P(No)`
`Score(No) = 0.600 × 0.400 × 0.357 = 0.0857`

#### Step 3: Compare Scores
Because `Score(No)` (`0.0857`) is higher than `Score(Yes)` (`0.0634`), Naive Bayes predicts **No** (the customer will not buy the computer).

---

## 3. K-NN vs. Naive Bayes: Quick Comparison

| Feature | K-Nearest Neighbors (K-NN) | Naive Bayes |
|---|---|---|
| **Core Mechanism** | Distance between data points | Conditional probability (Bayes' Theorem) |
| **Training Speed** | Instant (no training phase) | Very fast (counts probabilities) |
| **Prediction Speed** | Slow on large datasets (calculates all distances) | Extremely fast |
| **Feature Scaling** | Required (features must be on the same scale) | Not required |
| **Best Use Cases** | Recommendation systems, image similarity | Spam filtering, sentiment analysis, text classification |

---

## 4. Python Implementation (`scikit-learn`)

Here is how to train and compare both classifiers in Python:

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# 1. Load sample dataset
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 2. Scale features (important for K-NN distance calculations)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train and evaluate K-NN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)
print(f"K-NN Accuracy: {accuracy_score(y_test, knn.predict(X_test_scaled)):.2f}")

# 4. Train and evaluate Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, nb.predict(X_test)):.2f}")
```

---

## Summary

Use **K-NN** when your dataset is small, numeric, and has clear spatial clusters—just remember to scale your features first. Choose **Naive Bayes** when working with high-dimensional data like text documents or when you need fast real-time predictions.
