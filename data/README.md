# Data and attribution

The data files in this directory are governed by their own source terms; the
repository's MIT license does not replace those terms.

## Credit Risk Dataset

`credit_risk_dataset.csv` is the version 1 dataset published by laotse on
[Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset). The
dataset listing identifies the source data as CC0 1.0. It is described as
simulated credit-bureau data and is used only for a benchmark demonstration.

## O*NET occupation data

`onet_roles.json` is a processed local copy derived from the English O*NET
31.0 Database files for occupation data, reported titles, essential and
transferable skills, and software skills.

Attribution: This page includes information from the O*NET 31.0 Database by
the U.S. Department of Labor, Employment and Training Administration
(USDOL/ETA). Used under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
O*NET® is a trademark of USDOL/ETA. CrediLens has modified and processed
occupation titles, reported titles, skill ratings, and in-demand software
examples; USDOL/ETA has not approved, endorsed, or tested these modifications.

See the [O*NET Database](https://www.onetcenter.org/database.html) and its
[database license](https://www.onetcenter.org/license_db.html).

## Fraud benchmark

The PaySim raw CSV is not included. The checked-in `models/banking/fraud-risk-v2.joblib`
benchmark was trained from the PaySim Synthetic Financial Datasets For Fraud
Detection dataset, published by Edgar Lopez-Rojas / NTNU and distributed on
[Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1). The listing identifies
the dataset license as CC BY-SA 4.0. The model and metrics are based on
synthetic transactions and are not a production fraud detector.

> E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, “PaySim: A financial mobile
> money simulator for fraud detection,” 28th European Modeling and Simulation
> Symposium, 2016.

Review the dataset license before redistributing source data or derived
artifacts.

## Project-risk data

The IT Project training and experiment datasets are generated locally by
CrediLens code. They contain synthetic values and have no separate third-party
dataset license.
