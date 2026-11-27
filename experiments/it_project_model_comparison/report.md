# IT / PROJECT Synthetic Model Comparison

> These measurements describe agreement with CrediLens-generated synthetic labels only. They are not estimates of real-world accuracy, calibration, or operational effectiveness.

## Protocol

- Synthetic rows: 400; generation seed: 42; dataset SHA-256: `231da482da61080632d938e4b9f5f80493fa561951f642ac0a1583c687f5b092`.
- Synthetic target counts: `{'0': 19, '1': 381}` (0 = low synthetic risk, 1 = high synthetic risk).
- Stratified holdout: 20% test, 320 train, 80 test; seed 42.
- Training-only cross-validation: 5-fold StratifiedKFold; holdout data was not used for preprocessing, fitting, or cross-validation.
- Numeric features use training-fold median imputation and standardization; `technical_debt` is one-hot encoded. Class weighting is computed only from each training fold's labels, including XGBoost sample weights.
- Precision, recall, and F1 use positive label 1 (high synthetic risk), with the default 0.5 probability threshold. Specificity is recall for label 0 (low synthetic risk). ROC-AUC uses predicted probabilities.

## Class imbalance warning

The dataset contains 381 positive labels and 19 negative labels (95.2% positive). The holdout has only 4 low-risk examples. Accuracy and holdout metrics are therefore unstable and can conceal poor recognition of the minority class. A trivial always-high-risk predictor has holdout accuracy 0.9500, precision 0.9500, recall 1.0000, F1 0.9744; ROC-AUC is undefined for a constant-score predictor.

## Results

CV values are mean ± sample standard deviation across training folds. Train and test values are from the final selected configuration fit on the complete training split. All scores are 0–1.

| Model | CV accuracy | CV precision | CV recall | CV F1 | CV ROC-AUC | CV specificity | Train accuracy | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC | Test specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | 0.956 ± 0.034 | 0.997 ± 0.007 | 0.957 ± 0.040 | 0.976 ± 0.018 | 0.990 ± 0.011 | 0.933 ± 0.149 | 0.947 | 0.975 | 1.000 | 0.974 | 0.987 | 0.993 | 1.000 |
| decision_tree | 0.903 ± 0.023 | 0.976 ± 0.019 | 0.921 ± 0.034 | 0.948 ± 0.013 | 0.738 ± 0.188 | 0.533 ± 0.380 | 0.931 | 0.950 | 0.974 | 0.974 | 0.974 | 0.737 | 0.500 |
| random_forest | 0.953 ± 0.019 | 0.977 ± 0.014 | 0.974 ± 0.019 | 0.975 ± 0.010 | 0.946 ± 0.059 | 0.533 ± 0.298 | 0.981 | 0.975 | 0.987 | 0.987 | 0.987 | 0.944 | 0.750 |
| xgboost | 0.947 ± 0.034 | 0.980 ± 0.014 | 0.964 ± 0.024 | 0.972 ± 0.018 | 0.943 ± 0.051 | 0.600 ± 0.279 | 0.981 | 0.938 | 0.986 | 0.947 | 0.966 | 0.934 | 0.750 |

## Overfitting observations

- **logistic_regression:** no large positive ROC-AUC train-to-test gap observed on this split. ROC-AUC train − test = +0.002; largest absolute reported-metric gap is recall = -0.029. With only four low-risk holdout rows, this is a noisy descriptive check, not a definitive overfitting test.
- **decision_tree:** notable train-to-test ROC-AUC gap; possible overfitting/generalization gap. ROC-AUC train − test = +0.231; largest absolute reported-metric gap is specificity = +0.500. With only four low-risk holdout rows, this is a noisy descriptive check, not a definitive overfitting test.
- **random_forest:** moderate train-to-test ROC-AUC gap; interpret cautiously. ROC-AUC train − test = +0.056; largest absolute reported-metric gap is specificity = +0.250. With only four low-risk holdout rows, this is a noisy descriptive check, not a definitive overfitting test.
- **xgboost:** moderate train-to-test ROC-AUC gap; interpret cautiously. ROC-AUC train − test = +0.064; largest absolute reported-metric gap is specificity = +0.250. With only four low-risk holdout rows, this is a noisy descriptive check, not a definitive overfitting test.

## Limitations

- The labels are created by the project's synthetic formula and noise, not verified historical outcomes. Models can learn that formula without learning real project risk.
- The held-out test is small and contains very few examples from class 0; cross-validation folds also contain few minority examples.
- The listed models use fixed, documented regularization settings; this experiment does not tune on or inspect the test set.
- No production model, inference code, or model artifact is read for replacement or modified. Outputs are saved only in this experiment directory.

Re-run with `.venv\\Scripts\\python.exe experiments\\it_project_model_comparison\\run_comparison.py` from the repository root.
