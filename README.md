# CrediLens AI

CrediLens AI is a multi-industry risk intelligence platform blueprint implemented as a runnable starter project. The design follows the blueprint for explainable AI risk assessment, governance, compliance, and audit workflows across credit, IT, manufacturing, and other configurable domains.

## What is included

- Configurable industry and risk-type metadata
- Public demonstration workflow with synthetic examples and no required API key
- Analyst-authenticated Project Scanner for non-executing inspection of project archives and documents
- Module-aware required features, value validation, risk scoring, risk bands, and policy decisions
- Optional fitted-model inference registered per industry and risk type, with an explicit heuristic fallback for modules without a trained model
- Governance and compliance checks with per-rule evidence
- SQLite-persisted protected-workspace audit records and review-event history
- Minimal FastAPI-based REST API
- Example CLI runner
- Regression tests for the core engine

## Project layout

```text
CrediLens-AI/
├── README.md
├── requirements.txt
├── main.py
├── src/
│   └── crediens_ai/
│       ├── __init__.py
│       ├── config.py
│       ├── api/
│       │   ├── __init__.py
│       │   └── app.py
│       ├── risk/
│       │   ├── __init__.py
│       │   └── engine.py
│       └── tests/
│           └── __init__.py
└── tests/
    └── test_risk_platform.py
```

## Quick start

```bash
cd CrediLens-AI
python -m pip install -r requirements.txt

# Run the demo assessment flow
python main.py

# Compare and save an experimental synthetic IT project-risk model
python train_model.py --output models/it/project-risk-v1.joblib

# Run the regression suite
python -m pip install -r requirements-dev.txt
python -m pytest -q

# Start the browser app at http://127.0.0.1:8000
python start_server.py
```

Render installs the hash-locked Linux dependencies from `requirements.lock` and pins Python to 3.13.12. The lock targets 64-bit Linux and should not be used for local Windows installs. To regenerate it after changing `requirements.txt`, use a current uv release:

```bash
uv pip compile requirements.txt --python-version 3.13 --python-platform x86_64-manylinux_2_17 --generate-hashes --output-file requirements.lock
```

Review the resolved versions, scan the lock for known vulnerabilities, and verify a Linux-target install before deploying dependency changes.

The IT / PROJECT trainer generates its 400-row synthetic dataset with seed 42 by default. It compares Logistic Regression, Decision Tree, Random Forest, and available LightGBM/XGBoost backends using stratified five-fold tuning on the training split, selects by cross-validated balanced accuracy, then reports final holdout metrics. Numeric features receive training-fold median imputation and standard scaling; categorical features receive most-frequent imputation and one-hot encoding. Class weights are computed from training rows only. The artifact records the synthetic-data hash, generator, label semantics, split/CV settings, preprocessing, package versions, and model comparisons. The generated target is derived from a hand-authored formula and is highly imbalanced; all resulting metrics are pipeline experiments only, not evidence of real-world predictive accuracy. No other module is trained by this command.

## Public demo and protected workspace

Open `http://127.0.0.1:8000/dashboard` and select any supported industry/module. The public demo loads clearly labelled synthetic sample inputs and submits them to the real assessment engine without an API key. The results page shows the backend score on a 0–1 gauge, the backend category and policy decision, the submitted input values, available attributions, and recommendations. The downloadable JSON report contains those same score/category/decision values, scoring-method label, timestamp, recommendations, and an explanation/attribution availability note. The displayed percentage is rounded for readability; the exact backend probability remains in the report and is also shown on the page. Demo requests are not persisted to private audit history and reports do not include protected workspace records.

Heuristic scores are explicitly identified as rules, not trained-model predictions. Input summaries are not causal feature explanations. Local SHAP attributions are shown only when the registered model and SHAP output explain the same positive-class probability. LIME requires representative reference rows matching the registered model inputs; numeric and categorical columns are supported. `/api/risk/explain` accepts optional `reference_data` (2–500 rows), which is used only for the local explanation and is excluded from the persisted assessment input. SHAP is preferred for the dashboard's signed attribution chart when available; LIME reports the exact model probability separately from its approximate surrogate weights. When attribution is unavailable, the response states why instead of presenting input magnitudes as contributions. Neither method establishes causation. Do not use demonstration output to make real credit, fraud, safety, or other consequential decisions.

The staff-only workspace is separate at the bottom of the dashboard. It can read private audit history, review records, and model configuration only after an authorized key is entered. The key is held in page memory and is not stored in browser storage. Closing the workspace clears the key and removes displayed private data.

### Project Scanner

The dashboard's **Upload files for a first look** workflow accepts ZIP, PDF, DOCX, TXT, Markdown, CSV, XLSX, and XLS uploads without requiring an analyst key. It is a tightly bounded public demo: at most 3 files, 2 MiB combined, 1 MiB per file, 100 archive entries, 512 KiB per archive member, and a 5-second analysis budget. It inspects supplied bytes without running code, tests, scripts, installers, or build commands. It does not persist uploaded files, extracted text, or scan history; multipart upload buffers are closed after each request. Users should not upload secrets or sensitive personal information.

Automatic category detection selects IT / PROJECT only when source files or a software dependency manifest provide strong project-structure evidence. Filename hints for resume, credit, or operations documents are low-confidence suggestions and require a user choice. The IT project preview includes project structure, source-file counts, recognized dependency manifests, documentation facts, supplied test/coverage reports, and any explicitly labelled existing model inputs. XLS/XLSX parsing is read-only and bounded to 20 worksheets, 1,000 rows, and 100 columns. Unknown or conflicting values remain blank for user correction. An optional GitHub/GitLab HTTPS URL is recorded as a reference only; the server does not clone, fetch, or make network requests to the repository. The public upload assessment is preliminary and not independently verified.

All six services use `POST /api/demo/document-extraction/{industry}/{risk_type}` for the dashboard's bounded, public-demo extraction flow. The service-specific upload policies remain in force; extraction reuses the project, cyber, manufacturing, and banking parsers and only maps explicit source labels or structured columns to existing model inputs. The editable preview includes source locations, extraction confidence and review status. Missing or conflicting values remain blank. An explicit confirmation is required after review, and extraction never invokes model inference or persists uploaded files or extracted content. The older Cyber and Manufacturing evidence endpoints remain available for compatibility.

### Manufacturing intake

Equipment Risk and Supply Chain Risk retain their separate guided questions and supported file policies. Equipment accepts PDF, DOCX, TXT/LOG, CSV, XLSX/XLS, and supported images; Supply Chain accepts PDF, DOCX, TXT, CSV, XLSX, and XLS, but not images or ZIP files. Local OCR uses Tesseract for supported images and scanned PDF pages. It extracts only explicitly labelled values matching the current model inputs. Values show source locations and require human confirmation; conflicting and missing values stay blank.

The guided prompts cover machine type/age, breakdowns, maintenance, symptoms, operating condition, supplier count, delivery delays, critical-material availability, alternate suppliers, and current disruptions. Answers that do not exactly match an existing model input are contextual only and are not converted into measurements or scores. The current model schemas still require their existing numeric inputs, including equipment vibration/temperature/operating-hours readings and supply reliability/delivery-delay/inventory/concentration values. Do not guess missing values: when any required value is unknown, the dashboard explains that the existing score cannot be produced. Uploads and extracted data are not persisted.

OCR is local; no external OCR provider receives file content. Python OCR dependencies are declared in `requirements.txt`, and the repository-root `apt.txt` requests the Tesseract executable for the Render runtime. For local OCR, install Tesseract separately and make its executable available on `PATH`. If the executable or OCR dependencies are unavailable, affected files are reported as skipped; no value is fabricated. OCR recognition confidence reflects text recognition only, not the truth of a document. Scanned PDFs are limited to 20 pages per upload and OCR images/pages are bounded by pixel and time limits.

The separate `POST /api/v1/project-scan` endpoint remains analyst-authenticated and uses the configurable limits below; it does not persist files or scan history. The public upload endpoint is intentionally smaller and does not inherit higher staff-configured limits.

Default server-side limits are 8 MiB across uploads, 4 MiB per uploaded file, 2 MiB per archive member, 16 MiB expanded archive data, 300 ZIP entries, 12 path components, a 100:1 compression ratio, 8 uploaded files, and a 10-second analysis budget. The analysis budget is checked between files, archive entries, and text/CSV work; it cannot interrupt an individual third-party parser call. Configure lower or higher values with `CREDILENS_SCAN_MAX_UPLOAD_BYTES`, `CREDILENS_SCAN_MAX_FILE_BYTES`, `CREDILENS_SCAN_MAX_ARCHIVE_MEMBER_BYTES`, `CREDILENS_SCAN_MAX_ARCHIVE_TOTAL_BYTES`, `CREDILENS_SCAN_MAX_FILES`, `CREDILENS_SCAN_MAX_ARCHIVE_ENTRIES`, `CREDILENS_SCAN_MAX_ARCHIVE_DEPTH`, `CREDILENS_SCAN_MAX_COMPRESSION_RATIO`, and `CREDILENS_SCAN_MAX_ANALYSIS_SECONDS`. Values are bounded by hard ceilings in the scanner; malformed/out-of-range values fail closed with a service error.

ZIP entries are validated for path traversal, absolute/drive paths, symlinks, encryption, excessive nesting, entry count, size, and compression ratio. They are read in memory without filesystem extraction. The scanner detects file extensions/languages, basic dependency manifests (`requirements.txt`, `pyproject.toml`, and `package.json`), TODO/FIXME/XXX markers, a limited set of possible secret patterns (values are never reported), explicit labelled metric statements, structured task/defect rows, and supplied coverage/test reports. These local pattern checks are not a substitute for Bandit, Semgrep, secret-scanning services, or a dependency vulnerability scanner. No vulnerability database or external AI service is used. The report says vulnerability analysis is unavailable; it never treats a clean scan as proof of safety.

`pypdf`, `python-docx`, `openpyxl`, and `xlrd` are declared application dependencies for PDF, DOCX, XLSX, and XLS extraction. Excel files are opened read-only; formulas/macros are not executed. If a parser is unavailable or a workbook exceeds bounds, the file is listed as skipped with a reason. Scanned-image OCR is not configured. PDF pages with no extractable text are explicitly reported as unanalysed. CSV task counts require recognized task/title and status columns; bug counts require explicit bug/defect classification, and critical-bug counts additionally require a recognized severity on every classified defect row. Test coverage is accepted from machine-readable coverage reports or explicitly labelled values in documentation/spreadsheets. A supplied JUnit XML file is reported as supplied test output, not as a test run performed by CrediLens.

The scanner supports only the existing IT / PROJECT risk workflow. It records sources and locations for extracted values. Missing or conflicting metrics stay unknown; they are never silently converted to zero. Team size, bug counts, critical bugs, pending tasks, and technical-debt categories are populated only from explicit labels or recognized structured rows. Test coverage is taken from a parseable coverage report, not inferred from test files. Users must review/edit values before the existing engine is called; manual overrides are labelled in the downloaded combined report. The engine still requires all six fields (`team_size`, `bug_count`, `critical_bugs`, `pending_tasks`, `test_coverage`, `technical_debt`) and keeps its existing scoring formula. `HEURISTIC` results are not trained-model predictions. The scanner does not create SHAP/LIME attributions.

Scanner finding severity is intentionally conservative: `LOW` is an explicit unfinished-work marker (not a confirmed defect), `MEDIUM` is an unverified possible-secret pattern, and the scanner does not assign `HIGH` or `CRITICAL` because no configured analysis tool supports those claims. These criteria are also included in each scan report. Explicitly labelled document facts are returned with citations and marked `documented_unverified`; they are evidence, not validated commitments.

API endpoints: `POST /api/demo/file-analysis` (multipart field name `files`, public-demo limits above) and `POST /api/v1/project-scan` (multipart field name `files`, analyst API key required in `X-API-Key`, staff-configured limits above). The dashboard downloads JSON containing scan evidence and, after review, the consistent IT / PROJECT assessment result. No scanner PDF report exists. The public route is bounded but has no distributed rate limiter; apply gateway/edge rate limiting before relying on it for sustained public traffic. Protected audit, reviewer, and configuration routes remain authenticated.

### Service file intake

The assessment form has a reusable drag-and-drop/browse upload control for CREDIT, FRAUD, PROJECT, CYBER, EQUIPMENT, and SUPPLY_CHAIN. The allowed extensions are service-specific and are returned by `GET /api/upload-policies`: credit accepts PDF/CSV/XLSX/XLS/DOCX/TXT and supported images; fraud accepts those document and spreadsheet types plus ZIP log bundles (not images); IT project accepts those types, images, Markdown, and ZIP project bundles; cyber accepts those document and spreadsheet types, images, and ZIP log bundles; equipment and supply chain accept PDF/CSV/XLSX/XLS/DOCX/TXT and supported images. Supported images are JPEG, PNG, GIF, BMP, TIFF, and WebP; SVG is not accepted.

The general service upload endpoint is `POST /api/demo/uploads/{industry}/{risk_type}` with multipart field `files`. Current limits are 8 files, 4 MiB per file, and 8 MiB combined. The server validates allowed extensions against content signatures/structure, enforces size limits, and checks ZIP directory metadata for unsafe paths, symlinks, encryption, oversized expansion, excessive compression ratios, and entry-count limits. Archive entries are never extracted to disk. Files are held only while validating and are closed after the response. For non-Cyber services it returns file names, byte sizes, detected media types, and `VALIDATED_NOT_ANALYZED`; this general endpoint does not persist or score files. Cyber evidence extraction is isolated at `POST /api/demo/cyber-analysis`. Do not upload secrets or sensitive personal information. These public endpoints have no distributed rate limiter; use gateway/edge limits before sustained public traffic.

Example PowerShell request (use a configured analyst key in your local environment; do not paste it into source or reports):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/project-scan" `
  -H "X-API-Key: $env:CREDILENS_ANALYST_KEY" `
  -F "files=@C:\path\to\synthetic-project.zip"
```

A synthetic example conforming to the stable report schema is in [docs/project-scanner-sample.json](docs/project-scanner-sample.json). Report field names are versioned by `schema_version`; `metrics` values carry status and evidence references, and unknown values are JSON `null`.

`CREDILENS_API_KEYS` is optional for the public demo. Configure it only if you want to enable the protected workspace. Generate keys locally; do not commit or share them.

```powershell
$analystKey = "$([guid]::NewGuid().ToString('N'))$([guid]::NewGuid().ToString('N'))"
$reviewerKey = "$([guid]::NewGuid().ToString('N'))$([guid]::NewGuid().ToString('N'))"
$apiKeys = @{}
$apiKeys[$analystKey] = @{ role = "analyst"; subject = "local-analyst"; tenant_id = "local-team" }
$apiKeys[$reviewerKey] = @{ role = "reviewer"; subject = "local-reviewer"; tenant_id = "local-team" }
$env:CREDILENS_API_KEYS = $apiKeys | ConvertTo-Json -Compress

# Optional: use a trained artifact or a different audit database.
$env:CREDILENS_MODEL_ARTIFACT = "models\it\project-risk-v1.joblib"
# $env:CREDILENS_AUDIT_DB = "C:\data\credilens-audit.sqlite3"
```

Restart the server after setting environment variables. Protected audit records, reports, analytics, summaries, and review actions are scoped to the authenticated key's `tenant_id`. Configure the same trusted `tenant_id` for staff who must share a workspace; if omitted, the key's `subject` is used as its isolated tenant. Client-supplied organization names do not grant access. Analyst keys can create protected assessments and read records in their tenant. Reviewer and admin keys can also record human outcomes in their tenant; reviewer identity is derived from the configured key subject. Existing audit rows created before tenant scoping are kept in the database with no tenant assignment and are intentionally hidden from scoped API queries until an operator verifies and assigns their tenant.

## Deploy a free prototype on Render

The repository includes a Render Blueprint (`render.yaml`) for a free Python web service. To deploy it:

1. Sign in to Render and create a new Blueprint instance.
2. Connect the private `Harshith59/CrediLens-AI` GitHub repository and select its `main` branch.
3. Confirm the service plan is **Free**. Do not add a persistent disk or upgrade the service if you need to avoid paid resources.
4. No API key is required to run the public demonstration. If private staff features are needed, add `CREDILENS_API_KEYS` in the Render service's **Environment** settings as a secret JSON map from keys of at least 32 characters to role/subject objects. Do not put API keys in this repository or share them in chat. Example with placeholders only. Keys assigned to the same trusted tenant can collaborate; use distinct tenant IDs to isolate workspaces:

   ```json
   {
     "<analyst-key>": {"role": "analyst", "subject": "render-analyst", "tenant_id": "render-team"},
     "<reviewer-key>": {"role": "reviewer", "subject": "render-reviewer", "tenant_id": "render-team"}
   }
   ```

5. After deployment, open the generated `https://<service-name>.onrender.com/` URL. The dashboard and public demo work without setting `CREDILENS_API_KEYS`; protected staff endpoints return HTTP 503 until that optional configuration is valid.

The Free plan is intended for prototypes, not production: Render spins down inactive free web services, and their filesystems are ephemeral. This app's SQLite audit history will be lost on restarts, spin-downs, or redeployments. No persistent disk or paid database is configured. Free usage quotas apply; check [Render's current free plan limitations](https://render.com/docs/free) and billing controls before deploying. If the API-key secret is missing or invalid, protected API endpoints return HTTP 503; check that `CREDILENS_API_KEYS` is a JSON object mapping each key (at least 32 characters) to a valid role and non-empty subject. Back up the audit database before deploying the tenant-scope migration and explicitly verify ownership before assigning legacy rows.

### Manufacturing equipment module status

Manufacturing / Equipment is the most complete second demonstration module in this repository: it has a declared five-field input schema, a shared heuristic scorer, a demo case, module policy bands, and regression tests. Required inputs are `machine_age`, `vibration`, `temperature`, `maintenance_history` (`Current`, `Late`, or `Overdue`), and `operating_hours`. The current heuristic is:

```text
clamp(
  0.01 * machine_age
  + 0.08 * vibration
  + 0.02 * temperature
  + 0.12 * (operating_hours / 1000)
  + 0.20 when maintenance is Late or Overdue,
  0, 1
)
```

The score is rounded to four decimal places. Numeric inputs are checked for finiteness and non-negativity, but the repository does not define engineering units or validated upper limits for age, vibration, temperature, or operating hours. The synthetic sample therefore saturates at 1.0 under the prototype coefficients. This is a demonstration formula, not calibrated equipment-failure probability; a domain expert must define units, plausible ranges, weights, and validation data before real use.

## API overview

The service provides:

- `GET /` (redirects to dashboard)
- `GET /health`
- `GET /dashboard`
- `GET /api/catalog` (public supported-industry and risk-module names)
- `GET /api/demo/modules` (public field schemas and synthetic sample values)
- `GET /api/upload-policies` (public per-service file intake formats and limits)
- `GET /api/upload-policy/{industry}/{risk_type}` (public file intake policy for one service)
- `POST /api/demo/uploads/{industry}/{risk_type}` (public bounded file validation only; no extraction or persistence)
- `POST /api/demo/assessments` (public real assessment engine; does not persist to private audit history)
- `POST /api/demo/file-analysis` (public-demo, strictly bounded, non-executing project-file inspection; no persistence)
- `POST /api/demo/cyber-analysis` (public bounded cyber-evidence extraction preview; no scoring or persistence)
- `POST /api/demo/project-assessments` (public unpersisted IT / PROJECT assessment with user-uploaded evidence disclaimer)
- `POST /api/v1/project-scan` (analyst-authenticated, bounded, non-executing project inspection; no scan persistence)
- `GET /api/model-info` (protected)
- `GET /api/config/modules` (protected)
- `POST /api/risk/predict` (protected; stores a private audit record)
- `POST /api/risk/explain` (protected)
- `GET /api/audit?limit=20&offset=0`
- `GET /api/audit/{audit_id}`
- `GET /api/audit/{audit_id}/events`
- `GET /api/audit/{audit_id}/decision`
- `POST /api/audit/{audit_id}/review`
- `GET /api/analytics/graphs?start_date=YYYY-MM-DD&end_date=YYYY-MM-DD&interval=month` (protected; optional date and industry/risk-type filters; summarizes persisted assessments only)
- `GET /api/compliance/{audit_id}`
- `GET /api/reports/{audit_id}/json`
- `GET /api/reports/{audit_id}/html`
- `GET /api/reports/{audit_id}/png`
- `GET /api/summary`
- `GET /api/system/status`

Send the configured key using the `X-API-Key` header for protected endpoints. Prediction input must contain every feature declared by the selected module and no undeclared fields; numeric values must be finite and in range. Invalid schemas return HTTP 422; missing audit IDs return HTTP 404. Public demo requests are bounded by schema validation but do not currently have a distributed rate limiter; configure edge-level rate limiting before promoting the service beyond a low-traffic portfolio demo.

The analytics response supplies risk distribution, per-service risk-level counts, observed-period trends, a risk-severity matrix, and feature importance only where persisted model assessments include available local SHAP values. Empty sources are marked `NO_DATA`; public demo assessments and unpersisted document-extraction previews are excluded. Service risk counts are not directly comparable when their risk policies differ.

Example payload:

```json
{
  "industry": "IT",
  "risk_type": "PROJECT",
  "data": {
    "team_size": 12,
    "bug_count": 45,
    "critical_bugs": 8,
    "pending_tasks": 28,
    "test_coverage": 61,
    "technical_debt": "High"
  },
  "application_id": "demo-001"
}
```

## Notes

This project is intentionally a clean, modular foundation for the blueprint. It is not production-grade for regulated decision-making without legal, domain, and security review.

## Registering a trained model

`RiskAssessmentEngine` can use a fitted classifier when the model is registered for the exact industry, risk type, and version. The demo in `main.py` trains the IT project model, registers it, and then uses it for IT project assessments. Other modules continue to use heuristic scoring until a model is trained and registered for that specific module.

```python
engine.register_model(
    industry="IT",
    risk_type="PROJECT",
    model_version="project-risk-v1",
    model=training_result["model"],
    feature_columns=training_result["feature_columns"],
)
```

`train_model.py` writes a versioned joblib artifact containing the fitted pipeline, feature schema, module identity, model version, and evaluation metrics. Set `CREDILENS_MODEL_ARTIFACT` to that trusted file before API startup to register it; `/api/model-info` then reports the loaded model and metrics. If the variable is unset, the API does not train a model and continues using the explicitly reported heuristic fallback. Only load artifacts from trusted sources: joblib files can execute code during loading.

## Audit storage

The API stores assessment records and review events in SQLite at `.credilens/audit.sqlite3` by default. Set `CREDILENS_AUDIT_DB` to use a different SQLite file. Audit IDs are generated independently of application IDs; the audit events endpoint exposes the original assessment and subsequent review snapshots. The database contains submitted assessment data and should be protected accordingly. PostgreSQL and production access controls remain deployment work.

For the current safe, staged PostgreSQL migration approach—including schema mapping, protected export/import, verification, cutover, and rollback—see [the PostgreSQL migration plan](docs/postgresql-migration-plan.md). This is documentation only: the application and Render configuration still use SQLite, and no production database setting has been changed.

## Training and model evaluation

The reference trainer compares LightGBM, XGBoost, and Random Forest models. It generates out-of-fold probabilities from stratified folds of the training split, selects non-negative late-fusion weights that sum to one using those training-only validation probabilities, then evaluates the selected ensemble and each base model once on the held-out test split. Metrics include ROC-AUC, PR-AUC, precision, recall, F1, accuracy, Brier score, and confusion matrix. The default training command uses synthetic IT project data for demonstration; these metrics are not evidence of real-world or regulated-use performance.

The PNG report visualizes the score and scaled numeric input indicators; it is not a SHAP explanation or a causal attribution. Current model artifacts may require retraining with the same scikit-learn version used by the running service; joblib artifacts are version-sensitive and should only be loaded from trusted sources. SHAP/LIME integration, real-data pipeline validation, drift monitoring, and jurisdiction-specific rules still need domain validation before production use.
