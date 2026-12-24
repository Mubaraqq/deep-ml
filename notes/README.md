# Deep-ML Practice Notes: ML Mechanics from Scratch

Personal Colab notebooks and step-by-step explanations implementing core Machine Learning algorithms, preprocessing steps, and evaluation mechanics from scratch with NumPy.

> This `notes/` folder is maintained separately from Deep-ML's auto-synced files (`problems/`, `docs/`, `README.md`, `progress.json`, and `coverage.svg`) so personal study notes and notebooks never conflict with automatic syncs.

## Notebooks
- [`DeepML_Practice.ipynb`](./DeepML_Practice.ipynb) — Walkthroughs, formulas, and from-scratch NumPy implementations.

## Problems Covered
- **Problem #16: Feature Scaling Implementation** — Standardization `(x - mean) / std` (`ddof=0`) and min-max normalization `(x - min) / (max - min)` with NumPy (`axis=0`, rounded to 4 decimals).
- **Problem #18: Implement K-Fold Cross-Validation** — From-scratch train/test index split generator handling uneven fold sizes and optional shuffling, connected to `sklearn.model_selection.KFold`.

## Technologies Used
- Python
- NumPy
