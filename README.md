# CrediLens AI

CrediLens AI is a demonstration risk-intelligence platform with guided intake, document evidence review, risk reports, and a small set of benchmark models. Scores are not validated for consequential decisions.

## Quick start

Requirements: Python 3.13 (see `.python-version`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\start_server.py
```

Open [http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard). No API key is required for the public demo. On macOS/Linux, activate with `source .venv/bin/activate` and run `python scripts/start_server.py`.

Run tests with `python -m pip install -r requirements-dev.txt` followed by `python -m pytest -q`.

## Screenshots

![Risk services overview](docs/screenshots/dashboard.png)

![Credit sample assessment and report](docs/screenshots/credit-report.png)

## Services

| Industry | Service | What it reviews | Scoring status |
|---|---|---|---|
| Banking | Credit Risk | Income, loan details, credit history, and prior-default information | Trained benchmark model; labelled heuristic fallback |
| Banking | Fraud Risk | A transaction's simulation step, amount, and type | PaySim-trained benchmark model; labelled heuristic fallback |
| IT | Project Risk | Project delivery inputs such as bugs, tasks, coverage, and technical debt | Existing scoring path; the optional synthetic artifact is not included |
| IT | Cyber Risk | Reported vulnerabilities, failed logins, patch age, and MFA coverage | Rule-based heuristic |
| IT | Operational Risk | Operational software, delivery indicators, and coverage | Rule-based heuristic; Smart Intake supports coverage reports and issue CSVs |
| Manufacturing | Equipment Risk | Recorded machine readings and maintenance history | Rule-based heuristic |
| Manufacturing | Supply Chain Risk | Supplier reliability, delivery delays, inventory, and supplier concentration | Rule-based heuristic |

The Resume Checker and Project Scanner are additional tools, not risk-scoring services. The scanner inspects bounded uploads without running their contents. Resume scores are text-based checks, not hiring predictions.

## Features

- Guided assessments with synthetic samples, optional document intake, extracted-value review, and explicit confirmation.
- Smart Intake can calculate supported values from issue and transaction CSVs, coverage reports, SARIF, security logs, machine records, and supplier data. Critical-bug severity labels require user approval.
- Reports with risk bands, plain-language next steps, charts, model explanations where supported, and PDF/JSON downloads.
- Public demo data is synthetic and is not written to protected audit history.
- Optional protected workspace for tenant-scoped audit and review endpoints.
- Local document parsing; uploads and extracted text are not persisted by the demo endpoints.
- Credit and fraud benchmark documentation, including data preparation and evaluation limitations.

## Architecture

```mermaid
flowchart LR
    Browser[Dashboard and guided intake] --> API[FastAPI routes]
    API --> Intake[Validation and document extraction]
    Intake --> Review[Evidence preview and user confirmation]
    Review --> Engine[Module configuration and scoring]
    Engine --> Model[Trained model or labelled heuristic]
    Engine --> Report[Risk report and explanations]
    API --> Audit[SQLite protected audit store]
    API --> Resume[Resume checker]
    API --> Scanner[Non-executing project scanner]
```

The application code is under `src/credilens_ai/`; tests are under `tests/`; reference documentation is under `docs/`; local benchmark data is under `data/`; and runnable helpers are under `scripts/`. Model artifacts are stored under `models/`.

## Training scripts

```powershell
# Synthetic IT / Project experiment
python scripts\train_project_model.py --output models\it\project-risk-v1.joblib

# Public CREDIT benchmark (source CSV is already in data/)
python scripts\train_credit_model.py

# FRAUD benchmark; download PaySim separately, as described in docs/fraud-risk-model.md
python scripts\train_fraud_model.py --dataset C:\path\to\PaySim.csv
```

`scripts/demo_assessment.py` runs a local synthetic assessment. `requirements.lock` is the hash-locked Linux deployment dependency set used by the Render blueprint; it is not intended for Windows installs. After changing dependencies, regenerate and review the lock before deployment.

## Honest limitations

- These are demos and benchmarks, not production decision systems. Do not use the output for lending, fraud blocking, employment, safety, or other consequential decisions.
- CREDIT was trained on a dataset described by its publisher as simulated credit-bureau data. Its scores are uncalibrated, and its limited subgroup screen is not a fairness certification.
- FRAUD uses PaySim synthetic transactions. At the documented 0.50 threshold, the benchmark has a high false-positive burden and is not operationally suitable.
- IT Project synthetic targets are generated by project code; the model can learn that synthetic formula rather than real project outcomes. The optional project artifact is not bundled.
- Cyber, IT Operational, Equipment, and Supply Chain use rule-based heuristics, not trained-model predictions.
- Assessment history in the public demo is not saved. Protected audit data uses local SQLite by default; local or free-host filesystems may be ephemeral.
- File extraction only maps supported evidence to existing inputs. Unknown values stay unknown, extracted values require review, and uploads are not a substitute for authorised systems, sensors, or verified source records.
- OCR requires local Tesseract. The scanner uses bounded local checks, not a vulnerability database or complete secret scanner. Public endpoints have no distributed rate limiter.
- Only load model artifacts from trusted sources; `joblib` files can execute code when loaded.

## Data attribution and licenses

The repository's application code is licensed under MIT; see [LICENSE](LICENSE). Data and trained artifacts have separate source terms, documented in [data/README.md](data/README.md):

- The local Credit Risk dataset is the version 1 dataset by laotse on Kaggle, identified by its listing as **CC0 1.0**. It is described as simulated.
- `data/onet_roles.json` is derived from the English **O*NET 31.0 Database**, used under **CC BY 4.0**. Attribution and modification notice are in `data/README.md` and [docs/resume-module.md](docs/resume-module.md). O*NET® is a USDOL/ETA trademark; USDOL/ETA has not approved or endorsed these modifications.
- The bundled Fraud model was trained using **PaySim Synthetic Financial Datasets For Fraud Detection**, published by Edgar Lopez-Rojas / NTNU and distributed on Kaggle under **CC BY-SA 4.0**. The raw PaySim CSV is not included. The source paper is E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, “PaySim: A financial mobile money simulator for fraud detection,” 28th European Modeling and Simulation Symposium, 2016.
- IT Project training data is generated locally and synthetically.

Check source terms before redistributing data or model artifacts. Third-party Python packages retain their own licenses.

## Configuration and security

The demo needs no secret. To enable protected routes, set `CREDILENS_API_KEYS` in the deployment environment to a JSON object mapping each API key (at least 32 characters) to a principal such as `{"role":"analyst","subject":"team","tenant_id":"team"}`.

Generate a setup value without writing it to the repository:

```powershell
python scripts\generate_staff_keys.py
```

Use the generated JSON as the `CREDILENS_API_KEYS` deployment environment value. For a local process, set the environment variable and start the app in the same PowerShell process:

```powershell
$env:CREDILENS_API_KEYS = '<generated JSON>'
python scripts\start_server.py
```

Use a securely generated key; never put API keys, `.env` files, private keys, audit databases, or customer data in Git. The repository ignores common secret and local-data files; confirm the staged diff and secret scan before publishing.

The Render blueprint uses `requirements.lock`, starts `scripts/start_server.py`, and checks `/health`. The free service is for prototypes: its filesystem and SQLite history are not durable.

## Further documentation

- [Credit benchmark](docs/credit-risk-model.md)
- [Fraud benchmark](docs/fraud-risk-model.md)
- [Resume Checker](docs/resume-module.md)
- [Project Scanner sample report](docs/project-scanner-sample.json)
- [PostgreSQL migration plan](docs/postgresql-migration-plan.md)
