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
