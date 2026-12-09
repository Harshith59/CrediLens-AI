# FRAUD model benchmark

## Intended use and limitations

`fraud-risk-v2` is a public-data benchmark and demonstration model, not a production fraud detector. Its training data is synthetic, its output is uncalibrated, and its screening threshold is not an operational decision threshold. Do not use the score to block transactions or make other consequential decisions without validation on appropriately governed, representative data.

The legacy four-field FRAUD payload remains supported by the labelled rule-based `fraud-risk-v1` fallback. New benchmark inputs use `transaction_step`, `transaction_amount`, and `transaction_type`; they must come from a PaySim-style record. The simulation hour is not a real-world date.

## Dataset and attribution

The model uses the PaySim **Synthetic Financial Datasets For Fraud Detection** dataset, published by Edgar Lopez-Rojas / NTNU and distributed on Kaggle as [ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1). The Kaggle listing identifies the license as **CC BY-SA 4.0**. A public file mirror is available at [lordlinus/cosmosdb-graph-demo](https://github.com/lordlinus/cosmosdb-graph-demo/blob/main/load_data/data/PS_20174392719_1491204439457_log.csv).

PaySim simulates mobile-money transactions based on aggregated private transaction patterns. Its labels are simulated fraud outcomes; they are not labels from a live bank. Cite the source paper:

> E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, “PaySim: A financial mobile money simulator for fraud detection,” 28th European Modeling and Simulation Symposium, 2016.

Download the source CSV outside the repository and train the benchmark:

```powershell
curl.exe -L --fail -o "$env:TEMP\CrediLens-PaySim.csv" "https://media.githubusercontent.com/media/lordlinus/cosmosdb-graph-demo/main/load_data/data/PS_20174392719_1491204439457_log.csv"
.\.venv\Scripts\python.exe scripts\train_fraud_model.py --dataset "$env:TEMP\CrediLens-PaySim.csv"
```

The raw dataset is intentionally not bundled in the repository. The training script reads only `step`, `type`, `amount`, and `isFraud`.

## Features and leakage controls

| Model input | Source column | Meaning |
| --- | --- | --- |
| `transaction_step` | `step` | Simulation hour, 1–744; not a calendar timestamp |
| `transaction_amount` | `amount` | Reported transaction amount in the dataset's simulated currency |
| `transaction_type` | `type` | CASH_IN, CASH_OUT, DEBIT, PAYMENT, or TRANSFER |

`isFraud` is the target (`1` = simulated fraud). Customer and recipient identifiers are excluded. Balance columns are excluded because the dataset creator warns that cancelled fraud transactions make those values unsuitable for fraud detection. `isFlaggedFraud` is excluded because it is an existing rule flag and would leak detection outcomes.

## Imbalance and evaluation

The trainer uses a stratified holdout that retains the source fraud prevalence, compares logistic regression and a decision tree, and selects by five-fold average precision on a training-only sample. Training negatives are randomly downsampled to at most 50 per positive; the holdout is not downsampled. Both candidates use balanced class weights.

Training used 6,362,620 rows, including 8,213 simulated fraud examples (0.1291%). The stratified 20% holdout contains 1,272,524 rows at the same prevalence. On that holdout, the selected decision tree produced:

| Candidate | CV average precision* | Holdout precision | Holdout recall | Holdout PR-AUC | False positives | Missed fraud |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.148787 | 0.0037 | 0.9197 | 0.011862 | 410,625 | 132 |
| Decision tree (selected) | 0.557511 | 0.0102 | 0.8935 | 0.246147 | 142,233 | 175 |

Both candidates use a 0.50 screening threshold. The selected tree flags 143,701 holdout rows, of which 1,468 are labelled fraud. Its precision is about 1%; this is a serious false-positive burden, not an operationally acceptable result. The score is uncalibrated, and 0.50 is not a recommended operating point. Cross-validation average precision is calculated on the downsampled subset and must not be interpreted as the source-population PR-AUC. The large difference between cross-validation and holdout average precision is also a warning against relying on the cross-validation result.

The bundled model's exact row counts, prevalence, candidate metrics, and selected model are stored in the artifact and surfaced by the public assessment report. These results describe only PaySim's synthetic distribution and do not establish effectiveness on real transactions.

## Flagged transaction timeline

The dashboard timeline shows up to 12 transactions that the selected model flagged in its held-out benchmark set. Each entry includes the simulation hour, transaction type and amount, model score, dataset label, and a short local model reason when SHAP is available. Identifiers are never displayed. Reasons describe model behavior, not causes. An empty timeline means no held-out record crossed the demonstration threshold.

The timeline is a fixed benchmark snapshot, not live customer activity or a timeline of the user's submitted transaction.
