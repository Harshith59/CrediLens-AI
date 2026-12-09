# CREDIT model benchmark

## Intended use and limitations

CrediLens bundles a data-fitted CREDIT classifier as `credit-risk-v2`. It is a benchmark/demo model, not a lending or credit-approval system. The Kaggle listing describes its 32,581 records as simulating credit-bureau data. The held-out metrics below therefore do not establish real-world accuracy, calibration, fairness, or readiness for consequential decisions.

The model's positive class is `loan_status = 1` (default). Its output is an **uncalibrated default-risk score**. A score of 0.5 is used only for the reported classification metrics and subgroup screen; it is not a validated lending threshold. Human review and applicable legal/domain review remain necessary.

## Dataset and preparation

- Source: [Credit Risk Dataset by laotse on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset), dataset version 1.
- License: CC0 1.0.
- Local source copy: `data/credit_risk_dataset.csv`.
- The artifact records the source-file SHA-256, license, split settings, feature schema, metrics, and subgroup-screen results.
- 32,581 source rows contained 165 exact duplicate rows. Exact duplicates were removed before splitting, leaving 32,416 rows.
- The default rate after duplicate removal was 21.87%.
- 887 employment-length values were missing after duplicate removal and are median-imputed within each training fold. Interest-rate values are also missing in the source but interest rate is excluded from the model.
- The dataset's `loan_percent_income` value differs from `loan_amnt / person_income` for some rows. CrediLens consistently derives `loan_to_income_ratio = loan_amount / income` instead of using that inconsistent field.
- `loan_grade` and `loan_int_rate` are excluded because they may encode prior underwriting decisions. Age and home ownership are excluded from model inputs and retained only for a limited held-out subgroup screen.

The external fields required by the existing CREDIT API are annual income, loan amount, employment years, credit-history length in years, prior-default status, and recorded loan purpose. The model additionally receives the derived loan-to-income ratio. This is **not** a debt-to-income ratio: existing debts are not included because this dataset does not provide a compatible existing-debt field.

## Training and evaluation

The dataset was split once using an 80/20 stratified train/holdout split (`random_state=42`). Logistic regression and a decision tree were each tuned with stratified five-fold cross-validation on the training split. Candidate selection used mean cross-validated balanced accuracy. Numeric values use median imputation and standard scaling; categorical values use most-frequent imputation and one-hot encoding. Class weights are balanced. Holdout metrics were not used for candidate selection.

The holdout contains 6,484 rows. Classification metrics use a 0.50 threshold; confusion matrices are ordered `[[true negative, false positive], [false negative, true positive]]`.

| Candidate | CV balanced accuracy (mean ± SD) | Holdout accuracy | Holdout balanced accuracy | Precision | Recall | Specificity | ROC-AUC | PR-AUC | Brier score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.7220 ± 0.0108 | 0.7488 | 0.7237 | 0.4506 | 0.6791 | 0.7683 | 0.7928 | 0.5750 | 0.1771 |
| Decision tree (selected) | 0.7640 ± 0.0064 | 0.7912 | 0.7671 | 0.5161 | 0.7243 | 0.8099 | 0.8300 | 0.6598 | 0.1530 |
| Majority-class baseline | — | 0.7813 | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.5000 | 0.2187 | 0.1709 |

The majority baseline predicts no default for every row, so its higher accuracy reflects class imbalance and its zero recall is important. The selected tree's holdout confusion matrix is `[[4103, 963], [391, 1027]]`. Its Brier score is a benchmark measurement, not a calibration guarantee.

## Explanations and subgroup screen

Local SHAP values explain how input features shift the selected model's score for one case. The API checks that their signed sum matches the model's positive-class output. Plain-language reasons describe that model behavior and explicitly do not claim causation. If SHAP is unavailable or does not reconcile to the score, the response reports the limitation rather than inventing an explanation.

On the held-out split, demographic-parity selection-rate gaps at threshold 0.50 were:

- Age bands: 0.0547 (5.47 percentage points); assessed group rates were 0.2595–0.3142.
- Home-ownership groups: 0.1584 (15.84 percentage points); assessed group rates were 0.2141–0.3725. The `OTHER` group had 18 records and was excluded by the 100-record minimum.

These are limited screening statistics, not a fairness certification. The dataset has no sex or race labels. Age and home ownership were not model inputs but can still act as proxies. The gaps do not establish acceptable outcomes or rule out other disparities.

## Runtime behavior

The bundled trusted artifact is loaded at API startup for `BANKING/CREDIT`. Set `CREDILENS_CREDIT_MODEL_ARTIFACT` to override its path. If no credit artifact is present, the existing explicit heuristic fallback remains available and is reported as `HEURISTIC`; it is not presented as a trained prediction. Legacy CREDIT payloads using `credit_history` and `existing_debt` continue to use the labelled heuristic rather than being silently mapped to new model features.

The public demo's income and loan-amount sliders submit hypothetical, non-persisted assessments. Their displayed range uses the training split's 5th–95th percentiles and includes the current input if it is outside those bounds. They do not alter or save the original case. The report includes both candidate comparisons, local reasons, the derived loan-to-income ratio, and the subgroup screen.

Reproduce the checked-in artifact with:

```powershell
python scripts/train_credit_model.py
```

Only load model artifacts from trusted sources; `joblib` files can execute code when loaded.
