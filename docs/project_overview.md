# CrediLens AI Project Overview

## Purpose

CrediLens AI is a demonstration risk-intelligence platform for banking, IT, and manufacturing workflows. It provides guided evidence review, risk scoring, benchmark model reports, and optional protected audit endpoints.

## Core architecture

- Data layer: local benchmark data and synthetic dataset generation
- Model layer: tabular benchmark training and validation pipelines
- Explainability layer: SHAP/LIME attributions only when a compatible fitted model and the required feature/reference data are available; otherwise an explicit limitation
- Risk layer: probability scoring, policy bands, and review decisions
- Governance layer: compliance checks and evidence tracking
- API layer: REST endpoints for prediction, explainability, and audit queries
- Dashboard layer: responsive browser intake, evidence review, and service-specific reports
- Resume and scanner tools: text-based resume checks and bounded, non-executing project-file inspection

## Example workflow

1. Select an industry and risk type.
2. Validate the input payload.
3. Score the risk probability.
4. Map the score to a configurable risk band.
5. Trigger the policy decision and governance checks.
6. Store an audit record only when protected audit storage is configured and authorised; generate the explanation summary.
7. Return the result through the REST API or dashboard summary.

## Platform status

This repository is a runnable demonstration, not a production decision system. Credit and fraud benchmark models use public datasets with limitations documented in the repository; other services retain rule-based scoring. SHAP values are displayed only when they reconcile with the reported model probability; input magnitudes are never presented as attributions. Production use would require domain validation, durable storage, security review, data governance, and monitoring.
