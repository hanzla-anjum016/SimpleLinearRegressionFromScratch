# Simple Linear Regression — Built From Scratch

A from-scratch implementation of Simple Linear Regression (using only the core math, no `sklearn` model), verified against scikit-learn's `LinearRegression` on a salary prediction dataset.

## 📌 Overview

Rather than just using `sklearn.linear_model.LinearRegression`, this notebook implements the algorithm's `fit` and `predict` logic manually — calculating the slope and intercept directly from the Ordinary Least Squares formula — to build a deeper understanding of how linear regression actually works under the hood.

## 📂 Files

| File | Description |
|---|---|
| `simplelinearregression-from-scratch.ipynb` | Main notebook — custom implementation + verification against sklearn |
| `Salary_Data.csv` | Salary dataset (30 rows) — years of experience vs. salary |

## 🧪 Dataset

A small, simple dataset with two columns: years of experience and the corresponding salary — a classic dataset for demonstrating simple (single-feature) linear regression.

## 🔍 What the Notebook Covers

1. **Custom `SimpleLinearRegression` class** — implements:
   - `fit(X, y)`: calculates the slope using the covariance/variance formula (`Σ(x-x̄)(y-ȳ) / Σ(x-x̄)²`) and the intercept from `ȳ - slope * x̄`.
   - `predict(X)`: applies the standard line equation `y = slope * X + intercept`.
2. **Train/test split** on the dataset.
3. **Fitting the custom model** on the training data.
4. **Verification** — both models generate predictions for the *entire* test set, and their accuracy is compared using `r2_score`.

## 📊 Result

| Model | R² Score |
|---|---|
| Custom `SimpleLinearRegression` | 90.2446% |
| Scikit-learn `LinearRegression` | 90.2446% |

Both implementations produced an **identical R² score** on the full test set, confirming the custom implementation is mathematically correct and matches scikit-learn's behavior exactly, not just on a single data point.

## 🛠️ Requirements

```
pandas
numpy
scikit-learn
```

Install with:
```bash
pip install pandas numpy scikit-learn
```

## ▶️ How to Run

1. Make sure `Salary_Data.csv` is in the same directory as the notebook.
2. Open the notebook in Jupyter:
   ```bash
   jupyter notebook simplelinearregression-from-scratch.ipynb
   ```
3. Run all cells in order.

## 📚 Concepts Learned

- **The math behind Linear Regression**: the slope (`m`) and intercept (`b`) of the best-fit line are derived directly from the Ordinary Least Squares formula, rather than relying on a library to compute them.
- **Validating a custom implementation**: comparing predictions against a trusted, well-tested library (`scikit-learn`) — across the *entire* test set, not just a single point — is a solid way to confirm a from-scratch implementation is mathematically correct.
- **Vectorization over loops**: since `predict()` multiplies/adds a NumPy array by scalars (`slope`, `intercept`), NumPy automatically applies the operation to every element at once (broadcasting) — no explicit loop is needed to generate predictions for an entire array.

---

*Part of my Machine Learning practice journey — implementing core algorithms from scratch to understand them deeply.*
