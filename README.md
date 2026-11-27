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

# Train and save the synthetic IT project-risk reference model
python train_model.py --output models/it/project-risk-v1.joblib

# Run the regression suite
python -m pip install -r requirements-dev.txt
python -m pytest -q

# Start the browser app at http://127.0.0.1:8000
python start_server.py
```

## Public demo and protected workspace

Open `http://127.0.0.1:8000/dashboard` and select any supported industry/module. The public demo loads clearly labelled synthetic sample inputs and submits them to the real assessment engine without an API key. The results page shows the backend score on a 0–1 gauge, the backend category and policy decision, the submitted input values, available attributions, and recommendations. The downloadable JSON report contains those same score/category/decision values, scoring-method label, timestamp, recommendations, and an explanation/attribution availability note. The displayed percentage is rounded for readability; the exact backend probability remains in the report and is also shown on the page. Demo requests are not persisted to private audit history and reports do not include protected workspace records.

Heuristic scores are explicitly identified as rules, not trained-model predictions. Input summaries are not causal feature explanations. Local SHAP attributions are shown only when the registered model and SHAP output explain the same positive-class probability; LIME requires compatible numeric reference data. When those conditions are not met, the response states why attribution is unavailable instead of presenting input magnitudes as contributions. Do not use demonstration output to make real credit, fraud, safety, or other consequential decisions.

The staff-only workspace is separate at the bottom of the dashboard. It can read private audit history, review records, and model configuration only after an authorized key is entered. The key is held in page memory and is not stored in browser storage. Closing the workspace clears the key and removes displayed private data.

### Project Scanner

The dashboard's **Upload files for a first look** workflow accepts ZIP, PDF, DOCX, TXT, Markdown, and CSV uploads without requiring an analyst key. It is a tightly bounded public demo: at most 3 files, 2 MiB combined, 1 MiB per file, 100 archive entries, 512 KiB per archive member, and a 5-second analysis budget. It inspects supplied bytes without running code, tests, scripts, installers, or build commands. It does not persist uploaded files, extracted text, or scan history; multipart upload buffers are closed after each request. Users should not upload secrets or sensitive personal information.

Automatic category detection selects IT / PROJECT only when source files or a software dependency manifest provide strong project-structure evidence. Filename hints for resume, credit, or operations documents are low-confidence suggestions and require a user choice. Uploaded-file analysis currently supports IT / PROJECT only; general business operations, financial/credit documents, and resume/job-description matching do not have compatible upload extraction and scoring workflows yet. Choosing those categories does not call another risk engine. The IT project result displays extracted evidence, references, missing required metrics, and editable values before the existing project scorer is called. Unknown values are never silently replaced. The public upload assessment is explicitly preliminary, uncalibrated, and not independently verified.

The separate `POST /api/v1/project-scan` endpoint remains analyst-authenticated and uses the configurable limits below; it does not persist files or scan history. The public upload endpoint is intentionally smaller and does not inherit higher staff-configured limits.

Default server-side limits are 8 MiB across uploads, 4 MiB per uploaded file, 2 MiB per archive member, 16 MiB expanded archive data, 300 ZIP entries, 12 path components, a 100:1 compression ratio, 8 uploaded files, and a 10-second analysis budget. The analysis budget is checked between files, archive entries, and text/CSV work; it cannot interrupt an individual third-party parser call. Configure lower or higher values with `CREDILENS_SCAN_MAX_UPLOAD_BYTES`, `CREDILENS_SCAN_MAX_FILE_BYTES`, `CREDILENS_SCAN_MAX_ARCHIVE_MEMBER_BYTES`, `CREDILENS_SCAN_MAX_ARCHIVE_TOTAL_BYTES`, `CREDILENS_SCAN_MAX_FILES`, `CREDILENS_SCAN_MAX_ARCHIVE_ENTRIES`, `CREDILENS_SCAN_MAX_ARCHIVE_DEPTH`, `CREDILENS_SCAN_MAX_COMPRESSION_RATIO`, and `CREDILENS_SCAN_MAX_ANALYSIS_SECONDS`. Values are bounded by hard ceilings in the scanner; malformed/out-of-range values fail closed with a service error.

ZIP entries are validated for path traversal, absolute/drive paths, symlinks, encryption, excessive nesting, entry count, size, and compression ratio. They are read in memory without filesystem extraction. The scanner detects file extensions/languages, basic dependency manifests (`requirements.txt`, `pyproject.toml`, and `package.json`), TODO/FIXME/XXX markers, a limited set of possible secret patterns (values are never reported), explicit labelled metric statements, structured task/defect rows, and supplied coverage/test reports. These local pattern checks are not a substitute for Bandit, Semgrep, secret-scanning services, or a dependency vulnerability scanner. No vulnerability database or external AI service is used. The report says vulnerability analysis is unavailable; it never treats a clean scan as proof of safety.

`pypdf` and `python-docx` are declared application dependencies for PDF and DOCX text extraction. The parsers are imported lazily: if unavailable, those files are listed as skipped with a limitation. Scanned-image OCR is not configured. PDF pages with no extractable text are explicitly reported as unanalysed. CSV task counts require recognized task/title and status columns; bug counts require explicit bug/defect classification, and critical-bug counts additionally require a recognized severity on every classified defect row. Test coverage is accepted only from machine-readable coverage reports (or a CSV explicitly named as a coverage report). A supplied JUnit XML file is reported as supplied test output, not as a test run performed by CrediLens.

The scanner supports only the existing IT / PROJECT risk workflow. It records sources and locations for extracted values. Missing or conflicting metrics stay unknown; they are never silently converted to zero. Team size, bug counts, critical bugs, pending tasks, and technical-debt categories are populated only from explicit labels or recognized structured rows. Test coverage is taken from a parseable coverage report, not inferred from test files. Users must review/edit values before the existing engine is called; manual overrides are labelled in the downloaded combined report. The engine still requires all six fields (`team_size`, `bug_count`, `critical_bugs`, `pending_tasks`, `test_coverage`, `technical_debt`) and keeps its existing scoring formula. `HEURISTIC` results are not trained-model predictions. The scanner does not create SHAP/LIME attributions.

Scanner finding severity is intentionally conservative: `LOW` is an explicit unfinished-work marker (not a confirmed defect), `MEDIUM` is an unverified possible-secret pattern, and the scanner does not assign `HIGH` or `CRITICAL` because no configured analysis tool supports those claims. These criteria are also included in each scan report. Explicitly labelled document facts are returned with citations and marked `documented_unverified`; they are evidence, not validated commitments.

API endpoints: `POST /api/demo/file-analysis` (multipart field name `files`, public-demo limits above) and `POST /api/v1/project-scan` (multipart field name `files`, analyst API key required in `X-API-Key`, staff-configured limits above). The dashboard downloads JSON containing scan evidence and, after review, the consistent IT / PROJECT assessment result. No scanner PDF report exists. The public route is bounded but has no distributed rate limiter; apply gateway/edge rate limiting before relying on it for sustained public traffic. Protected audit, reviewer, and configuration routes remain authenticated.

### Service file intake

The assessment form has a reusable drag-and-drop/browse upload control for CREDIT, FRAUD, PROJECT, CYBER, EQUIPMENT, and SUPPLY_CHAIN. The allowed extensions are service-specific and are returned by `GET /api/upload-policies`: credit accepts PDF/CSV/XLSX/XLS/DOCX/TXT and supported images; fraud accepts those document and spreadsheet types plus ZIP log bundles (not images); IT project accepts those types, images, Markdown, and ZIP project bundles; cyber accepts those document and spreadsheet types, images, and ZIP log bundles; equipment and supply chain accept PDF/CSV/XLSX/XLS/DOCX/TXT and supported images. Supported images are JPEG, PNG, GIF, BMP, TIFF, and WebP; SVG is not accepted.

The service upload endpoint is `POST /api/demo/uploads/{industry}/{risk_type}` with multipart field `files`. Current limits are 8 files, 4 MiB per file, and 8 MiB combined. The server validates allowed extensions against content signatures/structure, enforces size limits, and checks ZIP directory metadata for unsafe paths, symlinks, encryption, oversized expansion, excessive compression ratios, and entry-count limits. Archive entries are never extracted to disk. Files are held only while validating and are closed after the response. The endpoint returns file names, byte sizes, detected media types, and `VALIDATED_NOT_ANALYZED`; it does not persist, semantically extract, assess, or feed files into the scoring engine. Users must still enter assessment values manually. Do not upload secrets or sensitive personal information. These public endpoints have no distributed rate limiter; use gateway/edge limits before sustained public traffic.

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
$apiKeys[$analystKey] = @{ role = "analyst"; subject = "local-analyst" }
$apiKeys[$reviewerKey] = @{ role = "reviewer"; subject = "local-reviewer" }
$env:CREDILENS_API_KEYS = $apiKeys | ConvertTo-Json -Compress

# Optional: use a trained artifact or a different audit database.
$env:CREDILENS_MODEL_ARTIFACT = "models\it\project-risk-v1.joblib"
# $env:CREDILENS_AUDIT_DB = "C:\data\credilens-audit.sqlite3"
```

Restart the server after setting environment variables. Analyst keys can create protected assessments and read reports/audit history. Reviewer and admin keys can also record human outcomes; reviewer identity is derived from the configured key subject.

## Deploy a free prototype on Render

The repository includes a Render Blueprint (`render.yaml`) for a free Python web service. To deploy it:

1. Sign in to Render and create a new Blueprint instance.
2. Connect the private `Harshith59/CrediLens-AI` GitHub repository and select its `main` branch.
3. Confirm the service plan is **Free**. Do not add a persistent disk or upgrade the service if you need to avoid paid resources.
4. No API key is required to run the public demonstration. If private staff features are needed, add `CREDILENS_API_KEYS` in the Render service's **Environment** settings as a secret JSON map from keys of at least 32 characters to role/subject objects. Do not put API keys in this repository or share them in chat. Example with placeholders only:

   ```json
   {
     "<analyst-key>": {"role": "analyst", "subject": "render-analyst"},
     "<reviewer-key>": {"role": "reviewer", "subject": "render-reviewer"}
   }
   ```

5. After deployment, open the generated `https://<service-name>.onrender.com/` URL. The dashboard and public demo work without setting `CREDILENS_API_KEYS`; protected staff endpoints return HTTP 503 until that optional configuration is valid.

The Free plan is intended for prototypes, not production: Render spins down inactive free web services, and their filesystems are ephemeral. This app's SQLite audit history will be lost on restarts, spin-downs, or redeployments. No persistent disk or paid database is configured. Free usage quotas apply; check [Render's current free plan limitations](https://render.com/docs/free) and billing controls before deploying. If the API-key secret is missing or invalid, protected API endpoints return HTTP 503; check that `CREDILENS_API_KEYS` is a JSON object mapping each key (at least 32 characters) to a valid role and non-empty subject.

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
- `GET /api/compliance/{audit_id}`
- `GET /api/reports/{audit_id}/json`
- `GET /api/reports/{audit_id}/html`
- `GET /api/reports/{audit_id}/png`
- `GET /api/summary`
- `GET /api/system/status`

Send the configured key using the `X-API-Key` header for protected endpoints. Prediction input must contain every feature declared by the selected module and no undeclared fields; numeric values must be finite and in range. Invalid schemas return HTTP 422; missing audit IDs return HTTP 404. Public demo requests are bounded by schema validation but do not currently have a distributed rate limiter; configure edge-level rate limiting before promoting the service beyond a low-traffic portfolio demo.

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
