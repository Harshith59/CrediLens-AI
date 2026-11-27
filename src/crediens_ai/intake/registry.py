"""Intake field registry — classifies every model feature by user accessibility.

Each field across all six risk services is assigned an accessibility level,
question text, input type, blocker message, and document source guidance.
No values are ever invented here; this module only describes how fields
should be collected and from where.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class FieldAccessibility(str, Enum):
    """How a model input field can be legitimately obtained from a user."""

    USER_EASY = "user_easy"
    """Safe to ask via a simple question — user knows the answer directly."""

    DOCUMENT_EXTRACTABLE = "document_extractable"
    """Must come from an uploaded file; a question alone is insufficient."""

    QUESTION_DERIVABLE = "question_derivable"
    """Can be obtained via a question + a deterministic computation
    (e.g. installation year → machine age in years)."""

    TECHNICAL_EVIDENCE_ONLY = "technical_evidence_only"
    """Must come from a technical report, sensor export, or security scan.
    A questionnaire estimate is not an adequate substitute."""

    CANNOT_BE_INVENTED = "cannot_be_invented"
    """Hard block. No questionnaire or simple upload can supply this.
    Must come from an authorised upstream system (e.g. fraud-detection API)."""


class InputType(str, Enum):
    """UI widget / transformation type for a field."""

    NUMBER = "number"
    """Plain integer or decimal input."""

    CURRENCY = "currency"
    """Monetary amount — strips currency symbols and parses k/m suffixes."""

    SLIDER = "slider"
    """0–100 percentage slider."""

    RADIO = "radio"
    """Single-choice button group (options list required)."""

    DATE = "date"
    """ISO 8601 date picker (YYYY-MM-DD) → days since that date."""

    YEAR = "year"
    """Four-digit year integer → age in years relative to today."""

    MONTH_YEAR = "month_year"
    """MM/YYYY string → months since that date."""

    READONLY = "readonly"
    """Field is displayed (with blocker message) but never editable by the user."""


@dataclass
class FieldIntakeConfig:
    """Full intake specification for a single model input feature."""

    model_field: str
    """Exact feature name expected by RiskAssessmentEngine.evaluate()."""

    accessibility: FieldAccessibility
    """How this field can be legitimately obtained."""

    label: str
    """Short display label shown in the review panel."""

    input_type: InputType
    """Widget type / transformation applied to raw user answer."""

    question: Optional[str] = None
    """Question text shown in the guided question form.
    None for READONLY / DOCUMENT_EXTRACTABLE fields."""

    unit: Optional[str] = None
    """Display unit shown next to the input (e.g. 'years', 'mm/s', '%')."""

    options: Optional[List[str]] = None
    """Allowed values for RADIO inputs — must match model categorical options exactly."""

    min_val: Optional[float] = None
    max_val: Optional[float] = None
    step: Optional[float] = None
    """Bounds and step size for numeric / slider inputs."""

    blocker_message: Optional[str] = None
    """Explanation shown when this field cannot be answered via question.
    Required for TECHNICAL_EVIDENCE_ONLY and CANNOT_BE_INVENTED fields."""

    computation_description: Optional[str] = None
    """Human-readable description of the transformation applied to the raw answer
    (e.g. 'Year 2010 is computed to 14 years as of today')."""

    doc_sources: List[str] = field(default_factory=list)
    """List of document types that can supply this field value."""

    guidance: Optional[str] = None
    """Extra help text shown beneath the question or blocker."""

    partial_ok: bool = True
    """If True the assessment can proceed (with a warning) even if this field
    is missing.  If False the assessment is BLOCKED until this field is filled."""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

INTAKE_REGISTRY: Dict[Tuple[str, str], List[FieldIntakeConfig]] = {

    # -----------------------------------------------------------------------
    # BANKING / CREDIT
    # -----------------------------------------------------------------------
    ("BANKING", "CREDIT"): [
        FieldIntakeConfig(
            model_field="income",
            accessibility=FieldAccessibility.USER_EASY,
            label="Annual Income",
            input_type=InputType.CURRENCY,
            question="What is your gross annual income before tax?",
            unit="per year",
            min_val=0.0,
            doc_sources=["Bank statement PDF", "Payslip PDF", "Tax return PDF"],
            guidance="Enter your total income from all employment sources before deductions.",
        ),
        FieldIntakeConfig(
            model_field="loan_amount",
            accessibility=FieldAccessibility.USER_EASY,
            label="Loan Amount Requested",
            input_type=InputType.CURRENCY,
            question="How much would you like to borrow?",
            min_val=0.0,
            guidance="Enter the total amount you are applying to borrow.",
        ),
        FieldIntakeConfig(
            model_field="credit_history",
            accessibility=FieldAccessibility.USER_EASY,
            label="Credit History",
            input_type=InputType.RADIO,
            question="How would you describe your overall credit history?",
            options=["Poor", "Fair", "Good", "Excellent"],
            doc_sources=["Credit bureau report PDF/CSV"],
            guidance=(
                "Poor: defaults or missed payments. "
                "Fair: some late payments. "
                "Good: mostly on time. "
                "Excellent: consistently on time, low utilisation."
            ),
        ),
        FieldIntakeConfig(
            model_field="existing_debt",
            accessibility=FieldAccessibility.USER_EASY,
            label="Total Existing Debt",
            input_type=InputType.CURRENCY,
            question=(
                "What is your total outstanding debt across all current "
                "loans, credit cards, and finance agreements?"
            ),
            min_val=0.0,
            doc_sources=["Bank statement PDF", "Loan statement PDF", "Credit bureau report PDF/CSV"],
            guidance="Include all outstanding balances you currently owe.",
        ),
        FieldIntakeConfig(
            model_field="employment_years",
            accessibility=FieldAccessibility.USER_EASY,
            label="Years in Current Employment",
            input_type=InputType.NUMBER,
            question="How many years have you been continuously employed in your current job?",
            unit="years",
            min_val=0.0,
            max_val=50.0,
            guidance="Enter 0 if you are currently unemployed or self-employed for less than a year.",
        ),
    ],

    # -----------------------------------------------------------------------
    # BANKING / FRAUD
    # -----------------------------------------------------------------------
    ("BANKING", "FRAUD"): [
        FieldIntakeConfig(
            model_field="transaction_amount",
            accessibility=FieldAccessibility.DOCUMENT_EXTRACTABLE,
            label="Transaction Amount",
            input_type=InputType.CURRENCY,
            question=None,
            min_val=0.0,
            doc_sources=["Transaction CSV", "Bank statement CSV/Excel", "Transaction log ZIP"],
            guidance="Upload a transaction file to populate this field.",
            partial_ok=True,
        ),
        FieldIntakeConfig(
            model_field="anomaly_score",
            accessibility=FieldAccessibility.CANNOT_BE_INVENTED,
            label="Anomaly Score",
            input_type=InputType.READONLY,
            question=None,
            blocker_message=(
                "An anomaly score (0–1) must be provided by an upstream fraud-detection "
                "system or computed from transaction log data. It cannot be answered "
                "manually or guessed — it is the most heavily weighted input (×0.45) "
                "and fabricating it would silently corrupt the risk score."
            ),
            partial_ok=False,
        ),
        FieldIntakeConfig(
            model_field="velocity",
            accessibility=FieldAccessibility.DOCUMENT_EXTRACTABLE,
            label="Transaction Velocity",
            input_type=InputType.NUMBER,
            question=None,
            unit="transactions (30-day window)",
            doc_sources=["Transaction CSV", "Transaction log ZIP"],
            guidance="Upload a transaction log to calculate transaction velocity automatically.",
            partial_ok=True,
        ),
        FieldIntakeConfig(
            model_field="account_age",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Account Age",
            input_type=InputType.MONTH_YEAR,
            question="When was this bank account opened? (Month and Year, e.g. 03/2020)",
            unit="months (computed)",
            min_val=0.0,
            computation_description=(
                "The number of months from the account opening date to today "
                "is computed automatically."
            ),
            partial_ok=True,
        ),
    ],

    # -----------------------------------------------------------------------
    # IT / PROJECT
    # -----------------------------------------------------------------------
    ("IT", "PROJECT"): [
        FieldIntakeConfig(
            model_field="team_size",
            accessibility=FieldAccessibility.USER_EASY,
            label="Team Size",
            input_type=InputType.NUMBER,
            question=(
                "How many people are currently on your project team, "
                "including contractors and part-time members?"
            ),
            unit="people",
            min_val=1.0,
            max_val=10000.0,
        ),
        FieldIntakeConfig(
            model_field="bug_count",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Open Bug Count",
            input_type=InputType.NUMBER,
            question="How many open bugs or defects are currently tracked in your issue tracker?",
            min_val=0.0,
            doc_sources=[
                "Jira export CSV", "GitHub Issues export CSV",
                "Linear export CSV", "Bug report spreadsheet (CSV/Excel)",
            ],
            guidance=(
                "You can also upload a CSV export from Jira, GitHub, or Linear "
                "to auto-fill this and the critical bug count."
            ),
        ),
        FieldIntakeConfig(
            model_field="critical_bugs",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Critical Bug Count",
            input_type=InputType.NUMBER,
            question="Of your open bugs, how many are classified as Critical or P0 severity?",
            min_val=0.0,
            doc_sources=["Jira export CSV", "GitHub Issues export CSV"],
            guidance="Extracted automatically from the same issue tracker export if uploaded.",
        ),
        FieldIntakeConfig(
            model_field="pending_tasks",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Pending Tasks",
            input_type=InputType.NUMBER,
            question=(
                "How many tasks or tickets are currently open and not yet started "
                "(backlog / to-do status)?"
            ),
            min_val=0.0,
            doc_sources=[
                "Jira export CSV", "GitHub Issues export CSV",
                "Linear export CSV", "Project board export CSV",
            ],
        ),
        FieldIntakeConfig(
            model_field="test_coverage",
            accessibility=FieldAccessibility.DOCUMENT_EXTRACTABLE,
            label="Test Coverage",
            input_type=InputType.SLIDER,
            question="What is your current automated test coverage percentage? (If known)",
            unit="%",
            min_val=0.0,
            max_val=100.0,
            step=1.0,
            doc_sources=[
                "coverage.xml (Cobertura)", "LCOV .info file",
                "pytest-cov HTML/JSON report", "JUnit XML with coverage data",
            ],
            guidance="Upload a coverage report to extract this automatically and precisely.",
        ),
        FieldIntakeConfig(
            model_field="technical_debt",
            accessibility=FieldAccessibility.USER_EASY,
            label="Technical Debt Level",
            input_type=InputType.RADIO,
            question="How would you describe your project's current level of technical debt?",
            options=["Low", "Medium", "High", "Critical"],
            guidance=(
                "Low: manageable, doesn't slow delivery. "
                "Medium: accumulating, some slowdown. "
                "High: significantly slowing delivery. "
                "Critical: urgent remediation required."
            ),
        ),
    ],

    # -----------------------------------------------------------------------
    # IT / CYBER
    # -----------------------------------------------------------------------
    ("IT", "CYBER"): [
        FieldIntakeConfig(
            model_field="failed_logins",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Failed Login Attempts",
            input_type=InputType.READONLY,
            blocker_message=(
                "Failed login counts must come from an authentication log, SIEM export, "
                "or security event report. This value cannot be answered manually — "
                "a questionnaire estimate is not an adequate substitute for measured "
                "login failure data."
            ),
            doc_sources=[
                "SIEM export CSV/TXT", "Windows Event Log CSV",
                "Auth log TXT/LOG", "Security report PDF", "SARIF file",
            ],
            partial_ok=True,
        ),
        FieldIntakeConfig(
            model_field="vulnerabilities",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Total Vulnerabilities",
            input_type=InputType.READONLY,
            blocker_message=(
                "Vulnerability counts must come from an authorised security scan report "
                "(Nessus, Qualys, OpenVAS, Snyk, Tenable, CodeQL, Semgrep, etc.). "
                "Manual answers are not an adequate substitute."
            ),
            doc_sources=[
                "Nessus CSV export", "Qualys CSV export", "OpenVAS XML",
                "Snyk JSON/CSV", "Tenable CSV", "SARIF file", "Security report PDF",
            ],
            partial_ok=True,
        ),
        FieldIntakeConfig(
            model_field="critical_vulnerabilities",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Critical Vulnerabilities",
            input_type=InputType.READONLY,
            blocker_message=(
                "Critical vulnerability counts are extracted from the same scan report "
                "as total vulnerabilities. Upload a supported security scan report."
            ),
            doc_sources=["Same as total vulnerabilities — extracted from the same scan report"],
            partial_ok=True,
        ),
        FieldIntakeConfig(
            model_field="patch_age",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Patch Age",
            input_type=InputType.DATE,
            question="When was the last time a security patch was applied system-wide? (YYYY-MM-DD)",
            unit="days (computed)",
            min_val=0.0,
            computation_description=(
                "The number of days between the patch date and today is computed automatically."
            ),
            guidance="Enter the date of the most recent system-wide OS or platform security update.",
        ),
        FieldIntakeConfig(
            model_field="mfa_coverage",
            accessibility=FieldAccessibility.USER_EASY,
            label="MFA Coverage",
            input_type=InputType.SLIDER,
            question=(
                "What percentage of your user accounts currently have "
                "multi-factor authentication (MFA) enabled?"
            ),
            unit="%",
            min_val=0.0,
            max_val=100.0,
            step=1.0,
            guidance="Include all user types: employees, contractors, service accounts where applicable.",
        ),
    ],

    # -----------------------------------------------------------------------
    # MANUFACTURING / EQUIPMENT
    # -----------------------------------------------------------------------
    ("MANUFACTURING", "EQUIPMENT"): [
        FieldIntakeConfig(
            model_field="machine_age",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Machine Age",
            input_type=InputType.YEAR,
            question=(
                "In what year was this equipment purchased or first put into service? "
                "(e.g. 2015)"
            ),
            unit="years (computed)",
            min_val=0.0,
            computation_description=(
                "The number of years from the installation year to today "
                "is computed automatically."
            ),
            doc_sources=["Equipment purchase records", "Maintenance log PDF/CSV"],
        ),
        FieldIntakeConfig(
            model_field="vibration",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Vibration Reading",
            input_type=InputType.READONLY,
            blocker_message=(
                "Vibration readings (mm/s) are physical sensor measurements. "
                "They cannot be guessed or estimated from a questionnaire. "
                "Upload a maintenance report, inspection record, or IoT/SCADA sensor "
                "export containing measured vibration readings."
            ),
            doc_sources=[
                "Maintenance report PDF/CSV", "Inspection record PDF",
                "IoT sensor export CSV", "SCADA log CSV",
            ],
            partial_ok=False,
        ),
        FieldIntakeConfig(
            model_field="temperature",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Operating Temperature",
            input_type=InputType.READONLY,
            blocker_message=(
                "Operating temperature readings are physical sensor measurements. "
                "They cannot be guessed or estimated. "
                "Upload a maintenance report, inspection log, or IoT sensor export "
                "containing measured temperature readings."
            ),
            doc_sources=[
                "Maintenance report PDF/CSV", "Inspection record PDF",
                "IoT sensor export CSV", "SCADA log CSV",
            ],
            partial_ok=False,
        ),
        FieldIntakeConfig(
            model_field="maintenance_history",
            accessibility=FieldAccessibility.USER_EASY,
            label="Maintenance Status",
            input_type=InputType.RADIO,
            question="Is the scheduled maintenance for this equipment currently up to date?",
            options=["Current", "Late", "Overdue"],
            guidance=(
                "Current: maintenance is on schedule. "
                "Late: maintenance is behind schedule. "
                "Overdue: maintenance is significantly past due."
            ),
        ),
        FieldIntakeConfig(
            model_field="operating_hours",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Total Operating Hours",
            input_type=InputType.NUMBER,
            question=(
                "What is the total number of operating hours recorded on "
                "this machine's meter or logbook?"
            ),
            unit="hours",
            min_val=0.0,
            doc_sources=[
                "Maintenance log PDF/CSV", "Equipment inspection report",
                "Machine logbook scan", "IoT sensor export CSV",
            ],
            guidance="Check the machine's hour meter or most recent maintenance report.",
        ),
    ],

    # -----------------------------------------------------------------------
    # MANUFACTURING / SUPPLY CHAIN
    # -----------------------------------------------------------------------
    ("MANUFACTURING", "SUPPLY_CHAIN"): [
        FieldIntakeConfig(
            model_field="supplier_reliability",
            accessibility=FieldAccessibility.USER_EASY,
            label="Supplier Reliability",
            input_type=InputType.SLIDER,
            question=(
                "Over the past 12 months, what percentage of orders from your "
                "suppliers were fulfilled on time and in full?"
            ),
            unit="%",
            min_val=0.0,
            max_val=100.0,
            step=1.0,
            doc_sources=["Supplier scorecard CSV/Excel", "Procurement report PDF"],
        ),
        FieldIntakeConfig(
            model_field="delivery_delay",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Average Delivery Delay",
            input_type=InputType.NUMBER,
            question=(
                "On average, how many days late are deliveries from your key suppliers?"
            ),
            unit="days",
            min_val=0.0,
            max_val=365.0,
            doc_sources=["Delivery history CSV/Excel", "Procurement report PDF"],
            guidance="Enter 0 if deliveries are typically on time.",
        ),
        FieldIntakeConfig(
            model_field="inventory_level",
            accessibility=FieldAccessibility.USER_EASY,
            label="Inventory Level",
            input_type=InputType.SLIDER,
            question=(
                "What is your current inventory level as a percentage of "
                "your normal target stock?"
            ),
            unit="%",
            min_val=0.0,
            max_val=100.0,
            step=1.0,
            doc_sources=["Inventory report CSV/Excel", "ERP export", "Warehouse management report"],
            guidance="100% means fully stocked to your normal target level.",
        ),
        FieldIntakeConfig(
            model_field="supplier_concentration",
            accessibility=FieldAccessibility.USER_EASY,
            label="Supplier Concentration",
            input_type=InputType.SLIDER,
            question=(
                "What percentage of your critical materials or components "
                "come from a single supplier or a small group of related suppliers?"
            ),
            unit="%",
            min_val=0.0,
            max_val=100.0,
            step=1.0,
            guidance=(
                "High concentration (e.g. >70%) indicates significant supply risk. "
                "Consider all Tier-1 and Tier-2 supplier dependencies."
            ),
        ),
    ],
    # -----------------------------------------------------------------------
    # 7. IT / OPERATIONAL
    # -----------------------------------------------------------------------
    ("IT", "OPERATIONAL"): [
        FieldIntakeConfig(
            model_field="code_complexity",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Code Complexity",
            input_type=InputType.READONLY,
            blocker_message=(
                "Code complexity must come from a static analysis report "
                "(SonarQube, Radon, or CodeClimate export)."
            ),
            doc_sources=["SonarQube report", "Static analysis CSV/PDF"],
            partial_ok=True,
        ),
        FieldIntakeConfig(
            model_field="bug_density",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Bug Density",
            input_type=InputType.READONLY,
            blocker_message=(
                "Bug density must come from QA/static-analysis metrics and cannot be guessed."
            ),
            doc_sources=["SonarQube report", "QA metrics CSV"],
            partial_ok=True,
        ),
        FieldIntakeConfig(
            model_field="open_issues",
            accessibility=FieldAccessibility.USER_EASY,
            label="Open Issues",
            input_type=InputType.NUMBER,
            question="How many open issues are currently tracked in your repository or board?",
            unit="issues",
            min_val=0,
            max_val=100_000,
            step=1,
            doc_sources=["Jira / GitHub Issues CSV"],
        ),
        FieldIntakeConfig(
            model_field="sprint_velocity",
            accessibility=FieldAccessibility.USER_EASY,
            label="Sprint Velocity (%)",
            input_type=InputType.SLIDER,
            question="What percentage of planned sprint points are typically completed on time?",
            unit="%",
            min_val=0.0,
            max_val=100.0,
            step=1.0,
            doc_sources=["Jira / Linear sprint report"],
        ),
        FieldIntakeConfig(
            model_field="technical_debt",
            accessibility=FieldAccessibility.QUESTION_DERIVABLE,
            label="Technical Debt",
            input_type=InputType.RADIO,
            question="How would you rate your system's current technical debt?",
            options=["Low", "Medium", "High", "Critical"],
            doc_sources=["SonarQube report"],
        ),
        FieldIntakeConfig(
            model_field="test_coverage",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Test Coverage",
            input_type=InputType.READONLY,
            blocker_message=(
                "Test coverage must be extracted from a coverage report (.xml, .lcov, .info) "
                "and cannot be inferred from source code alone."
            ),
            unit="%",
            min_val=0.0,
            max_val=100.0,
            doc_sources=["coverage.xml", "lcov.info"],
            partial_ok=True,
        ),
        FieldIntakeConfig(
            model_field="failed_deployments",
            accessibility=FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            label="Failed Deployments",
            input_type=InputType.READONLY,
            blocker_message=(
                "Failed deployment counts must come from CI/CD pipeline logs or release reports."
            ),
            doc_sources=["CI/CD deployment log", "Release report CSV"],
            partial_ok=True,
        ),
    ],
}


# ---------------------------------------------------------------------------
# Public helper functions
# ---------------------------------------------------------------------------

def get_intake_config(industry: str, risk_type: str) -> List[FieldIntakeConfig]:
    """Return the full intake config list for a service, or [] if unsupported."""
    return INTAKE_REGISTRY.get((industry.upper(), risk_type.upper()), [])


def get_field_config(
    industry: str, risk_type: str, model_field: str
) -> Optional[FieldIntakeConfig]:
    """Return intake config for a single field, or None if not found."""
    for cfg in get_intake_config(industry, risk_type):
        if cfg.model_field == model_field:
            return cfg
    return None


def get_blocked_fields(industry: str, risk_type: str) -> List[FieldIntakeConfig]:
    """Return fields that are hard blockers (partial_ok=False and not question-answerable)."""
    return [
        c for c in get_intake_config(industry, risk_type)
        if c.accessibility in (
            FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
            FieldAccessibility.CANNOT_BE_INVENTED,
        )
        and not c.partial_ok
    ]


def is_complete_assessment_possible(
    industry: str, risk_type: str, filled_fields: set
) -> bool:
    """Return True only when every hard-blocked field has a confirmed value."""
    return all(b.model_field in filled_fields for b in get_blocked_fields(industry, risk_type))
