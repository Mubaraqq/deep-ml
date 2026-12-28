# Deep-ML Practice Notes: ML Mechanics from Scratch

Personal Colab notebooks and step-by-step explanations implementing core Machine Learning algorithms, preprocessing steps, and evaluation mechanics from scratch with NumPy.

This `notes/` folder is maintained separately from Deep-ML's auto-synced files (`problems/`, `docs/`, `README.md`, `progress.json`, and `coverage.svg`) so personal study notes and notebooks never conflict with automatic syncs.

## Notebooks
- `DeepML_Practice.ipynb` — Walkthroughs, formulas, and from-scratch NumPy implementations.

## Problems Covered

### Problem #16: Feature Scaling Implementation
Standardization `(x - mean) / std` with `ddof=0`, and min-max normalization `(x - min) / (max - min)` using NumPy. Applied along `axis=0` (per feature) and rounded to 4 decimals.

### Problem #18: Implement K-Fold Cross-Validation
Built a from-scratch train/test index split generator handling uneven fold sizes and optional shuffling. Connected the output pairs to `sklearn.model_selection.KFold`.

### Problem #193: Compute Confusion Matrix with Normalization
Implemented a K×K confusion matrix from scratch:
- Raw count tallying for each `(true, predicted)` pair
- Normalization modes: `None`, `'true'` (row-wise / recall-style), `'pred'` (column-wise / precision-style), `'all'` (overall proportion)
- Zero-division handling with `np.divide(..., out=cm, where=...)`

### Problem #833: Macro F1 Score for Multi-Class Classification
Implemented Macro F1 from scratch:
- Union of classes from `y_true` and `y_pred`
- One-vs-rest TP/FP/FN tallying per class
- Per-class precision, recall, and F1 with zero-division guards
- Unweighted average across all classes

### Problem #254: Silhouette Score for Clustering Evaluation
Implemented the Silhouette Score from scratch:
- `a(i)`: mean distance to other points in the same cluster
- `b(i)`: minimum mean distance to points in any other cluster
- Per-sample `s(i) = (b - a) / max(a, b)`
- Overall score = mean of all `s(i)`, rounded to 4 decimals
- Handled edge cases: one cluster, all singletons, singleton samples

---

## Problem #827: Elbow Method for K-Means

- Implemented K-Means from scratch to compute WCSS (inertia) for each candidate k.
- Deterministic init: centroids = X[:k].
- Lloyd loop: assign nearest centroid (squared Euclidean), recompute means, handle empty clusters.
- Early stopping when assignments stop changing.
- Computes WCSS using final assignments and centroids.
- Example: X = [[0], [1], [10], [11]], k_values = [1, 2] → [101.0, 1.0].
