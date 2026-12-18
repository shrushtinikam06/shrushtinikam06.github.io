---
layout: post
title: "How Linear Regression Works: From Hand-Calculated Math to Predicting House Prices in Python"
date: 2026-12-18
categories: [Machine Learning, Python]
tags: [linear-regression, scikit-learn, supervised-learning, tutorial]
---

Machine Learning often feels like a black box—you feed data into a library, call `.fit()`, and get predictions out. To truly understand how models learn, it helps to strip away the abstractions and look at the math happening underneath.

In this tutorial, we will break down **Linear Regression**, one of the foundational algorithms in Supervised Learning. First, we will calculate a linear regression model completely by hand using a simple dataset. Then, we will scale that exact same concept into a working Python pipeline to predict house prices using `scikit-learn`.

---

## 1. What is Supervised Learning?

In **Supervised Learning**, we train a model using labeled data—meaning every input example (X) is paired with the correct output (Y). The algorithm's job is to find the mathematical relationship between X and Y so it can accurately predict outputs for new, unseen inputs.

Supervised learning splits into two main tasks:

* **Classification:** Predicting a discrete category or class (e.g., whether an email is *Spam* or *Not Spam*).
* **Regression:** Predicting a continuous numerical value (e.g., predicting a *house price* or a *student's exam score*).

---

## 2. Understanding Linear Regression

Regression models how a **dependent variable (Y)**—the target we want to predict—changes as an **independent variable (X)**—the input feature—changes.

* **Positive Regression:** As X increases, Y also increases (e.g., more years of experience leads to a higher salary).
* **Negative Regression:** As X increases, Y decreases (e.g., as a vehicle's age increases, its resale price drops).

When that relationship follows a straight line, we represent it with the standard linear equation:

\[Y = mX + b\]

Where:
* **Y** = Dependent variable (predicted value)
* **X** = Independent variable (input feature)
* **m** = Slope of the line (how much Y changes for every 1-unit increase in X)
* **b** = Y-intercept (the baseline value of Y when X = 0)

---

## 3. Calculating Linear Regression by Hand

Before writing any Python code, let's solve a small problem manually to see how an algorithm finds the optimal values for m and b.

Suppose we want to predict the **Price (Y)** of a pizza based on its **Diameter (X)** using the following three data points:
* 8-inch pizza = \$10
* 10-inch pizza = \$13
* 12-inch pizza = \$16

### Step 1: Find the Means
First, calculate the average (mean) for both X and Y:

\[\bar{X} = \frac{8 + 10 + 12}{3} = 10\]

\[\bar{Y} = \frac{10 + 13 + 16}{3} = 13\]

### Step 2: Calculate Deviations
Next, find how far each data point deviates from its mean (X - X̄ and Y - Ȳ):

| Diameter (X) | Price (Y) | X - X̄ | Y - Ȳ | \[(X - \bar{X})(Y - \bar{Y})\] | \[(X - \bar{X})^2\] |
|---|---|---|---|---|---|
| 8 | 10 | 8 - 10 = -2 | 10 - 13 = -3 | (-2)(-3) = 6 | (-2)² = 4 |
| 10 | 13 | 10 - 10 = 0 | 13 - 13 = 0 | (0)(0) = 0 | (0)² = 0 |
| 12 | 16 | 12 - 10 = 2 | 16 - 13 = 3 | (2)(3) = 6 | (2)² = 4 |
| **Sum (Σ)** | — | — | — | **12** | **8** |

### Step 3: Solve for Slope (m) and Intercept (b)
Using the Ordinary Least Squares (OLS) formulas, we calculate the slope m:

\[m = \frac{\Sigma (X - \bar{X})(Y - \bar{Y})}{\Sigma (X - \bar{X})^2} = \frac{12}{8} = 1.5\]

A slope of **1.5** means that for every 1-inch increase in diameter, the pizza price increases by **\$1.50**.

Now, plug m, X̄, and Ȳ into the line equation to solve for the intercept b:

\[b = \bar{Y} - (m \times \bar{X})\]

\[b = 13 - (1.5 \times 10) = 13 - 15 = -2\]

### Step 4: Make a Prediction
Our trained linear model is now **Y = 1.5X - 2**. If a customer orders a **20-inch pizza** (X = 20), we can predict its price:

\[Y = 1.5(20) - 2 = 30 - 2 = 28\]

The predicted price for a 20-inch pizza is **\$28**.

---

## 4. Scaling Up: Predicting House Prices in Python

Calculating slope and intercept by hand works great for 3 rows and 1 feature. However, real-world datasets have thousands of rows and multiple features (e.g., square footage, bedrooms, and location).

To handle real-world data, we follow a standard 6-stage Machine Learning pipeline:

| Stage | Goal |
|---|---|
| **1. Load Data** | Import libraries and read the dataset into memory. |
| **2. Preprocess** | Handle missing values and convert text categories into numbers. |
| **3. Split Data** | Separate features (X) from the target (Y), then split into training and testing sets. |
| **4. Train** | Fit the Linear Regression model to the training data. |
| **5. Predict** | Generate price predictions on unseen test data. |
| **6. Evaluate** | Measure accuracy using metrics like R² Score or Mean Absolute Error (MAE). |

### Complete Python Implementation

Here is how to build and evaluate this pipeline using `pandas` and `scikit-learn`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the dataset
df = pd.read_csv('house_prices.csv')

# 2. Preprocess: Remove missing values and encode categorical text columns
df.dropna(inplace=True)
df = pd.get_dummies(df, columns=['Location'], drop_first=True)

# 3. Define Features (X) and Target (y)
# Using drop() ensures we include Area, Bedrooms, AND the newly encoded Location columns
X = df.drop('Price', axis=1)
y = df['Price']

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict on unseen test data
y_pred = model.predict(X_test)

# 6. Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: \${mae:,.2f}")
print(f"R² Score: {r2:.3f}")
```

### Key Code Takeaways

* **One-Hot Encoding (`pd.get_dummies`):** Linear regression only understands numbers. Converting a text column like `Location` into binary columns (`0`s and `1`s) allows the model to weigh neighborhood differences mathematically. Using `drop_first=True` avoids redundant columns (the dummy variable trap).
* **Reproducible Splits (`random_state=42`):** Setting a `random_state` ensures your 80/20 train-test split stays identical every time you run the script, making debugging and model comparisons reliable.
* **Evaluation Metrics:** While **Mean Absolute Error (MAE)** tells you the average dollar amount your predictions are off by, the **$R^2$ Score** (coefficient of determination) tells you how well your features explain the variance in house prices (closer to `1.0` is better).

---

## Summary

Whether you are solving a 3-row pizza problem on paper or training a model on thousands of housing records in Python, Linear Regression relies on the exact same core principle: finding the line (or hyperplane) that minimizes the distance between actual values and predicted values.
