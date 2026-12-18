---
layout: post
title: "How Decision Trees Split Data: Calculating Entropy and Information Gain by Hand (ID3)"
date: 2026-12-18
categories: [Machine Learning, Algorithms]
tags: [decision-tree, id3, entropy, information-gain, python]
---

Decision Trees are among the most intuitive algorithms in Machine Learning because they mimic how humans make choices—by asking a sequence of yes-or-no questions. However, how does an algorithm decide *which* question to ask first?

In this guide, we will look inside the **ID3 (Iterative Dichotomiser 3)** algorithm. We will calculate **Entropy** and **Information Gain** completely by hand on a classic weather dataset, and then implement a Decision Tree classifier in Python using `scikit-learn`.

---

## 1. Anatomy of a Decision Tree

A Decision Tree breaks down a dataset into smaller subsets while building an associated tree structure:

* **Root Node:** The topmost node representing the entire dataset and the best initial split.
* **Decision (Internal) Nodes:** Nodes that test a specific feature (e.g., *Is Outlook Sunny?*) and split the data into branches.
* **Leaf (Terminal) Nodes:** The final output nodes that assign a class label (e.g., *Play Tennis: Yes* or *No*).

---

## 2. Core Math: Entropy and Information Gain

To pick the best feature for each split, the ID3 algorithm uses two mathematical metrics from Information Theory.

### A. Entropy (Measuring Disorder)
**Entropy** measures the impurity or randomness in a dataset. 
* If all examples belong to a single class (100% pure), **Entropy = 0**.
* If examples are split 50/50 between two classes (maximum disorder), **Entropy = 1**.

For a dataset \(S\) with positive (\(p_+\)) and negative (\(p_-\)) proportions, Entropy is calculated as:

\[\text{Entropy}(S) = -p_+ \log_2(p_+) - p_- \log_2(p_-)\]

### B. Information Gain (Measuring Purity Improvement)
**Information Gain (IG)** measures how much a feature reduces entropy after splitting the dataset. The feature with the **highest Information Gain** becomes the decision node.

\[\text{Gain}(S, A) = \text{Entropy}(S) - \sum_{v \in \text{Values}(A)} \frac{\vert{}S_v\vert{}}{\vert{}S\vert{}} \text{Entropy}(S_v)\]

---

## 3. Step-by-Step Hand Calculation (ID3 Example)

Let's use a 14-day dataset to predict whether we will **Play Tennis (Yes/No)** based on **Outlook** and **Temperature**.

| Day | Outlook | Temperature | Play Tennis |
|---|---|---|---|
| 1 | Sunny | Hot | No |
| 2 | Sunny | Hot | No |
| 3 | Overcast | Hot | Yes |
| 4 | Rain | Mild | Yes |
| 5 | Rain | Cool | Yes |
| 6 | Rain | Cool | No |
| 7 | Overcast | Cool | Yes |
| 8 | Sunny | Mild | No |
| 9 | Sunny | Cool | Yes |
| 10 | Rain | Mild | Yes |
| 11 | Sunny | Mild | Yes |
| 12 | Overcast | Mild | Yes |
| 13 | Overcast | Hot | Yes |
| 14 | Rain | Mild | No |

### Step 1: Calculate Total Entropy of the Target
Out of **14 total days**, there are **9 Yes** and **5 No**:

\[\text{Entropy}(S) = -\frac{9}{14}\log_2\left(\frac{9}{14}\right) - \frac{5}{14}\log_2\left(\frac{5}{14}\right)\]

\[\text{Entropy}(S) = -0.643(-0.637) - 0.357(-1.485) = 0.410 + 0.530 = \mathbf{0.940}\]

### Step 2: Calculate Information Gain for "Outlook"
The **Outlook** feature has three values: *Sunny*, *Overcast*, and *Rain*.

1. **Sunny (5 days: 2 Yes, 3 No):**
   \[\text{Entropy}(\text{Sunny}) = -\frac{2}{5}\log_2\left(\frac{2}{5}\right) - \frac{3}{5}\log_2\left(\frac{3}{5}\right) = \mathbf{0.971}\]

2. **Overcast (4 days: 4 Yes, 0 No):**
   \[\text{Entropy}(\text{Overcast}) = -\frac{4}{4}\log_2(1) - 0 = \mathbf{0}\]

3. **Rain (5 days: 3 Yes, 2 No):**
   \[\text{Entropy}(\text{Rain}) = -\frac{3}{5}\log_2\left(\frac{3}{5}\right) - \frac{2}{5}\log_2\left(\frac{2}{5}\right) = \mathbf{0.971}\]

Now, compute the **Information Gain for Outlook**:

\[\text{Gain}(S, \text{Outlook}) = 0.940 - \left[ \frac{5}{14}(0.971) + \frac{4}{14}(0) + \frac{5}{14}(0.971) \right]\]

\[\text{Gain}(S, \text{Outlook}) = 0.940 - [0.347 + 0 + 0.347] = \mathbf{0.246}\]

### Step 3: Calculate Information Gain for "Temperature"
The **Temperature** feature has three values: *Hot*, *Mild*, and *Cool*.

1. **Hot (4 days: 2 Yes, 2 No):** \(\text{Entropy}(\text{Hot}) = \mathbf{1.000}\)
2. **Mild (6 days: 4 Yes, 2 No):** \(\text{Entropy}(\text{Mild}) = -\frac{4}{6}\log_2\left(\frac{4}{6}\right) - \frac{2}{6}\log_2\left(\frac{2}{6}\right) = \mathbf{0.918}\)
3. **Cool (4 days: 3 Yes, 1 No):** \(\text{Entropy}(\text{Cool}) = -\frac{3}{4}\log_2\left(\frac{3}{4}\right) - \frac{1}{4}\log_2\left(\frac{1}{4}\right) = \mathbf{0.811}\)

Now, compute the **Information Gain for Temperature**:

\[\text{Gain}(S, \text{Temperature}) = 0.940 - \left[ \frac{4}{14}(1.000) + \frac{6}{14}(0.918) + \frac{4}{14}(0.811) \right]\]

\[\text{Gain}(S, \text{Temperature}) = 0.940 - [0.286 + 0.393 + 0.232] = \mathbf{0.029}\]

### Step 4: Choose the Root Node
Comparing the Information Gains:
* **Outlook Gain:** `0.246`
* **Temperature Gain:** `0.029`

Because **Outlook** gives the highest Information Gain (`0.246`), it becomes the **Root Node** of our Decision Tree. Notice that whenever Outlook is *Overcast*, the entropy is `0`, meaning the tree immediately predicts **Yes** without needing further splits.

---

## 4. Implementing a Decision Tree in Python

Here is how to build the exact same entropy-based Decision Tree using `scikit-learn`:

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

# 1. Create the dataset
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast',
                'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool',
                    'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Play': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes',
             'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}
df = pd.DataFrame(data)

# 2. Convert text features into numerical columns
X = pd.get_dummies(df[['Outlook', 'Temperature']])
y = df['Play']

# 3. Train Decision Tree using 'entropy' (ID3 criterion)
clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
clf.fit(X, y)

# 4. Display the learned decision rules
tree_rules = export_text(clf, feature_names=list(X.columns))
print(tree_rules)
```

---

## Summary

The ID3 algorithm builds Decision Trees greedily from the top down by selecting whichever feature maximizes **Information Gain** (and minimizes **Entropy**) at every step. While `scikit-learn` automates this process in milliseconds, understanding the underlying math helps you prevent overfitting using parameters like `max_depth` and `min_samples_split`.
