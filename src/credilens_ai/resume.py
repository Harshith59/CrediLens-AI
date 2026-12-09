import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

from credilens_ai.project_scanner.scanner import ScanLimits, _parse_docx, _parse_pdf


_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "onet_roles.json"
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d[\d\s().-]{6,}\d")
_MEASUREMENT = re.compile(
    r"(?:\b\d+(?:[,.]\d+)?\s?(?:%|percent\b|million\b|thousand\b|hours?\b|days?\b|weeks?\b|months?\b|years?\b|"
    r"users?\b|customers?\b|projects?\b|tickets?\b|revenue\b|costs?\b|employees?\b|people\b|teams?\b|sites?\b|"
    r"transactions?\b|incidents?\b|requests?\b|records?\b)|[$€£]\s?\d)",
    re.IGNORECASE,
)
_IMPACT_WORDS = re.compile(
    r"\b(increased|decreased|reduced|improved|saved|grew|delivered|cut|raised|"
    r"achieved|generated|optimized|optimised|automated|completed|managed)\b",
    re.IGNORECASE,
)
_HEADING_ALIASES = {
    "summary": ("summary", "profile", "objective", "about me", "professional summary"),
    "experience": ("experience", "employment", "work history", "professional experience"),
    "education": ("education", "academic background", "qualifications"),
    "skills": ("skills", "technical skills", "core competencies", "competencies"),
    "projects": ("projects", "selected projects", "key projects"),
}
_SYNONYM_GROUPS = (
    ("javascript", "js", "ecmascript"),
    ("typescript", "ts"),
    ("python", "py"),
    ("c sharp", "c#", "c sharp programming"),
    ("customer service", "customer support", "client support"),
    ("project management", "project coordination"),
    ("microsoft excel", "ms excel", "excel"),
    ("microsoft powerpoint", "ms powerpoint", "powerpoint"),
    ("microsoft word", "ms word", "word processing"),
    ("communication", "verbal communication", "written communication"),
    ("problem solving", "problem-solving", "troubleshooting"),
    ("teamwork", "team collaboration", "collaboration"),
    ("data analysis", "data analytics", "data analysis skills"),
    ("machine learning", "ml"),
    ("artificial intelligence", "ai"),
    ("customer relationship management", "crm"),
    ("search engine optimization", "seo"),
    ("user experience", "ux"),
    ("user interface", "ui"),
)
_SYNONYM_LOOKUP = {
    alias: group
    for group in _SYNONYM_GROUPS
    for alias in group
}


@lru_cache(maxsize=1)
def load_occupation_data() -> dict[str, Any]:
    with _DATA_PATH.open("r", encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data.get("roles"), list) or not data["roles"]:
        raise ValueError("The processed O*NET occupation dataset contains no roles")
    return data


@lru_cache(maxsize=1)
def _catalogue_skill_map() -> dict[str, str]:
    result: dict[str, str] = {}
    for role in load_occupation_data()["roles"]:
        skills = (
            role.get("core_skills", [])
            + role.get("supporting_skills", [])
            + role.get("technology_skills", [])
        )
        for skill in skills:
            for alias in _skill_group(skill):
                result.setdefault(_normalize(alias), skill)
    return result


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w+#.-]+", " ", value.casefold())).strip()


def _skill_group(skill: str) -> tuple[str, ...]:
    normalized = _normalize(skill)
    return _SYNONYM_LOOKUP.get(normalized, (normalized,))


def _contains_term(text: str, term: str) -> bool:
    normalized_text = f" {_normalize(text)} "
    normalized_term = _normalize(term)
    if not normalized_term:
        return False
    return f" {normalized_term} " in normalized_text


def _role_similarity(title: str, role: dict[str, Any]) -> float:
    query = _normalize(title)
    labels = [role["title"], *role.get("alternate_titles", [])]
    best = 0.0
    query_tokens = set(query.split())
    for label in labels:
        candidate = _normalize(label)
        if not candidate:
            continue
        token_union = query_tokens | set(candidate.split())
        token_score = len(query_tokens & set(candidate.split())) / len(token_union) if token_union else 0
        best = max(best, 0.7 * SequenceMatcher(None, query, candidate).ratio() + 0.3 * token_score)
        if candidate == query:
            return 1.0
    return best


def suggest_roles(query: str, limit: int = 8) -> list[dict[str, Any]]:
    normalized = _normalize(query)
    if not normalized:
        return []
    roles = load_occupation_data()["roles"]
    direct = []
    for role in roles:
        labels = [role["title"], *role.get("alternate_titles", [])]
        normalized_labels = [_normalize(label) for label in labels]
        if any(label.startswith(normalized) for label in normalized_labels):
            direct.append((0.99, role))
        elif any(normalized in label for label in normalized_labels):
            direct.append((0.9, role))
    ranked = direct if direct else [
        (_role_similarity(query, role), role)
        for role in roles
    ]
    ranked.sort(key=lambda item: (-item[0], item[1]["title"].casefold()))
    return [
        {
            "title": role["title"],
            "uri": role["uri"],
            "similarity": round(score * 100),
        }
        for score, role in ranked[:limit]
        if score >= 0.35
    ]


def _match_role(title: str) -> tuple[dict[str, Any], float, bool]:
    roles = load_occupation_data()["roles"]
    normalized = _normalize(title)
    ranked = sorted(
        ((_role_similarity(title, role), role) for role in roles),
        key=lambda item: (-item[0], item[1]["title"].casefold()),
    )
    if not ranked:
        raise ValueError("No occupation profiles are available")
    score, role = ranked[0]
    exact = any(
        normalized == _normalize(label)
        for label in [role["title"], *role.get("alternate_titles", [])]
    )
    return role, score, exact


def _description_requirements(description: str) -> list[str]:
    found: list[str] = []
    tokens = _normalize(description).split()
    catalogue = _catalogue_skill_map()
    found_groups: set[tuple[str, ...]] = set()
    index = 0
    max_phrase_words = 12
    while index < len(tokens):
        skill = None
        phrase_length = 0
        for end in range(min(len(tokens), index + max_phrase_words), index, -1):
            candidate = " ".join(tokens[index:end])
            if candidate in catalogue:
                skill = catalogue[candidate]
                phrase_length = end - index
                break
        if skill:
            group = _skill_group(skill)
            if group not in found_groups:
                found.append(skill)
                found_groups.add(group)
            index += phrase_length
        else:
            index += 1
    return found


def _skill_is_present(resume_text: str, requirement: str) -> bool:
    return any(_contains_term(resume_text, term) for term in _skill_group(requirement))


def _ats_readiness(resume_text: str) -> dict[str, Any]:
    text = resume_text.strip()
    words = re.findall(r"\b[\w+#.-]+\b", text)
    word_count = len(words)
    present_sections = [
        name
        for name, headings in _HEADING_ALIASES.items()
        if any(
            re.search(rf"(?im)^\s*{re.escape(heading)}(?:\s*[:|\-]\s*.*)?\s*$", text)
            for heading in headings
        )
    ]
    section_score = round(25 * len(present_sections) / len(_HEADING_ALIASES))
    email_found = bool(_EMAIL.search(text))
    phone_found = bool(_PHONE.search(text))
    contact_score = (10 if email_found else 0) + (10 if phone_found else 0)
    readable = len(text) >= 300 and sum(character.isalnum() or character.isspace() for character in text) / max(len(text), 1) >= 0.82
    readable_score = (10 if len(text) >= 80 else 0) + (10 if readable else 0)
    metric_count = len(_MEASUREMENT.findall(text))
    impact_count = len(_IMPACT_WORDS.findall(text))
    measurable_score = min(15, metric_count * 3, impact_count * 3)
    if 250 <= word_count <= 1200:
        length_score = 10
    elif 150 <= word_count < 250 or 1201 <= word_count <= 1600:
        length_score = 7
    elif 80 <= word_count < 150 or 1601 <= word_count <= 2000:
        length_score = 4
    else:
        length_score = 0
    bullet_count = len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", text))
    formatting_score = (5 if len(present_sections) >= 3 else 0) + (5 if bullet_count >= 2 else 0)

    components = {
        "sections": {"score": section_score, "out_of": 25, "weight": "25%"},
        "contact_information": {"score": contact_score, "out_of": 20, "weight": "20%"},
        "readable_text": {"score": readable_score, "out_of": 20, "weight": "20%"},
        "measurable_results": {"score": measurable_score, "out_of": 15, "weight": "15%"},
        "length": {"score": length_score, "out_of": 10, "weight": "10%"},
        "formatting": {"score": formatting_score, "out_of": 10, "weight": "10%"},
    }
    score = sum(item["score"] for item in components.values())
    missing_sections = [name for name in _HEADING_ALIASES if name not in present_sections]
    weak_points = []
    if missing_sections:
        weak_points.append(f"Missing or unclear sections: {', '.join(missing_sections)}.")
    if not email_found or not phone_found:
        missing = [name for name, present in (("email", email_found), ("phone number", phone_found)) if not present]
        weak_points.append(f"Contact details are incomplete: add a valid {' and '.join(missing)}.")
    if not readable:
        weak_points.append("The extracted text is short or difficult to read; use a text-based PDF or DOCX with selectable text.")
    if metric_count < 2 or impact_count < 2:
        weak_points.append("Add specific outcomes with numbers, scope, or percentages where you can support them.")
    if length_score < 10:
        weak_points.append(f"The resume has {word_count} words; a concise, readable length is usually easier to scan.")
    if formatting_score < 10:
        weak_points.append("Use clear section headings and simple bullet points; visual formatting cannot be fully assessed from extracted text.")
    return {
        "score": score,
        "components": components,
        "present_sections": present_sections,
        "missing_sections": missing_sections,
        "word_count": word_count,
        "contact_information": {"email_found": email_found, "phone_found": phone_found},
        "readable_text": readable,
        "measurable_result_mentions": metric_count,
        "impact_word_mentions": impact_count,
        "bullet_count": bullet_count,
        "weak_points": weak_points,
    }


def check_resume(
    *,
    job_title: str,
    resume_text: str,
    job_description: str = "",
    source_file: str | None = None,
) -> dict[str, Any]:
    role, similarity, exact_role = _match_role(job_title)
    has_description = bool(job_description.strip())
    if has_description:
        requirements = _description_requirements(job_description)
        core: set[str] = set(requirements)
        supporting: set[str] = set()
        technology: set[str] = set()
        requirements_source = "job_description"
    else:
        core = set(role.get("core_skills", []))
        supporting = set(role.get("supporting_skills", [])) - core
        technology = set(role.get("technology_skills", [])) - core - supporting
        requirements = sorted(core | supporting | technology, key=str.casefold)
        requirements_source = "onet_occupation_profile"

    def split_skills(skills: set[str]) -> tuple[list[str], list[str]]:
        matched = sorted(
            (skill for skill in skills if _skill_is_present(resume_text, skill)),
            key=str.casefold,
        )
        return matched, sorted(skills - set(matched), key=str.casefold)

    matched_core, missing_core = split_skills(core)
    matched_supporting, missing_supporting = split_skills(supporting)
    matched_technology, missing_technology = split_skills(technology)
    keyword_matches = sorted(
        (skill for skill in requirements if _contains_term(resume_text, skill)),
        key=str.casefold,
    )
    if has_description:
        match_score = round(100 * len(matched_core) / len(core)) if core else 0
        score_weights = {"job_description_skills": "100%"}
    else:
        parts = []
        if core:
            parts.append((0.7, len(matched_core) / len(core)))
        if supporting:
            parts.append((0.2, len(matched_supporting) / len(supporting)))
        if technology:
            parts.append((0.1, len(matched_technology) / len(technology)))
        total_weight = sum(weight for weight, _ in parts)
        match_score = round(100 * sum(weight * fraction for weight, fraction in parts) / total_weight) if total_weight else 0
        score_weights = {
            "core_skills": "70%",
            "supporting_skills": "20%",
            "in_demand_software_skills": "10%",
        }

    ats = _ats_readiness(resume_text)
    skill_importance = (
        {}
        if has_description
        else {
            skill: role.get("skill_importance", {}).get(skill)
            for skill in requirements
            if skill in role.get("skill_importance", {})
        }
    )
    report_indicators = {
        "skills": {
            "score": match_score,
            "basis": "Weighted, synonym-aware coverage of the selected role profile or recognized job-description skills.",
        },
        "keywords": {
            "score": round(100 * len(keyword_matches) / len(requirements)) if requirements else 0,
            "basis": "Exact phrase coverage of recognized role-skill terms; synonym matches are not counted here.",
        },
        "formatting": {
            "score": round(100 * ats["components"]["formatting"]["score"] / ats["components"]["formatting"]["out_of"]),
            "basis": "The existing checklist for clear section headings and simple bullet points.",
        },
        "experience": {
            "score": 100 if "experience" in ats["present_sections"] else 0,
            "basis": "Whether a recognized experience heading is present, not the quality or length of experience.",
        },
        "projects": {
            "score": 100 if "projects" in ats["present_sections"] else 0,
            "basis": "Whether a recognized projects heading is present, not project quality.",
        },
    }
    ats_checklist = [
        {
            "label": "Role profile",
            "passed": exact_role,
            "detail": "The entered title matched this role profile." if exact_role else "Confirm that the closest suggested role profile is the one you intended.",
        },
        {
            "label": "Resume sections",
            "passed": not ats["missing_sections"],
            "detail": "All five expected section headings were found." if not ats["missing_sections"] else f"Missing or unclear: {', '.join(ats['missing_sections'])}.",
        },
        {
            "label": "Email address",
            "passed": ats["contact_information"]["email_found"],
            "detail": "An email address was found." if ats["contact_information"]["email_found"] else "No email address was found.",
        },
        {
            "label": "Phone number",
            "passed": ats["contact_information"]["phone_found"],
            "detail": "A phone number was found." if ats["contact_information"]["phone_found"] else "No phone number was found.",
        },
        {
            "label": "Readable text",
            "passed": ats["readable_text"],
            "detail": "Extracted text meets the checklist's readability checks." if ats["readable_text"] else "Extracted text is short or difficult to read.",
        },
        {
            "label": "Measurable results",
            "passed": ats["measurable_result_mentions"] >= 2 and ats["impact_word_mentions"] >= 2,
            "detail": f"Found {ats['measurable_result_mentions']} measurable mentions and {ats['impact_word_mentions']} impact words; the checklist expects at least two of each.",
        },
        {
            "label": "Recommended length",
            "passed": 250 <= ats["word_count"] <= 1200,
            "detail": f"The extracted resume has {ats['word_count']} words; the full-score range is 250–1,200.",
        },
        {
            "label": "Simple formatting",
            "passed": ats["components"]["formatting"]["score"] == ats["components"]["formatting"]["out_of"],
            "detail": "Clear headings and simple bullet points were found." if ats["components"]["formatting"]["score"] == ats["components"]["formatting"]["out_of"] else "The checklist did not find both clear headings and simple bullet points.",
        },
    ]
    fixes = []
    missing_skills = sorted(missing_core + missing_supporting + missing_technology, key=str.casefold)
    if missing_skills:
        fixes.append(f"Add truthful evidence for the missing role skills: {', '.join(missing_skills[:5])}.")
    if ats["missing_sections"]:
        fixes.append(f"Add clear sections for: {', '.join(ats['missing_sections'][:5])}.")
    if not ats["contact_information"]["email_found"] or not ats["contact_information"]["phone_found"]:
        fixes.append("Add current contact details, including an email address and phone number.")
    if ats["measurable_result_mentions"] < 2:
        fixes.append("Rewrite experience bullets to show measurable outcomes you can substantiate.")
    if ats["word_count"] < 250 or ats["word_count"] > 1200:
        fixes.append("Adjust the resume length so the most relevant experience is easy to scan.")
    if ats["bullet_count"] < 2:
        fixes.append("Use plain headings and simple bullet points instead of dense paragraphs or complex layouts.")
    if not exact_role:
        fixes.append(f"Confirm that “{role['title']}” is the closest O*NET occupation for “{job_title.strip()}”.")
    if has_description and not requirements:
        fixes.insert(0, "No O*NET catalogue skills were recognized in the pasted job description; include explicit skill names for a useful match.")

    dataset = load_occupation_data()
    return {
        "job_title": job_title.strip(),
        "role_match": {
            "title": role["title"],
            "code": role["id"],
            "uri": role["uri"],
            "similarity": round(similarity * 100),
            "exact": exact_role,
            "requires_confirmation": not exact_role,
        },
        "requirements_source": requirements_source,
        "job_description_requirements_found": len(requirements) if has_description else None,
        "match_score": match_score,
        "match_score_method": {
            "weights": score_weights,
            "synonyms_used": True,
            "occupation_skill_tiers": {
                "core_skills": "O*NET Importance rating (IM) >= 4.0",
                "supporting_skills": "O*NET Importance rating (IM) >= 3.0 and < 4.0",
                "technology_skills": "O*NET software example flagged In Demand=Y",
                "note": "The skill tiers and thresholds are CrediLens processing, not O*NET labels.",
            },
            "note": "The match score is a skills-overlap measure, not a probability, hiring prediction, or measure of resume truth.",
        },
        "skills": {
            "required": sorted(requirements, key=str.casefold),
            "matched": sorted(matched_core + matched_supporting + matched_technology, key=str.casefold),
            "missing": missing_skills,
            "keyword_matches": keyword_matches,
            "importance": skill_importance,
            "matched_core": matched_core,
            "missing_core": missing_core,
            "matched_supporting": matched_supporting,
            "missing_supporting": missing_supporting,
            "matched_technology": matched_technology,
            "missing_technology": missing_technology,
        },
        "ats_readiness_score": ats["score"],
        "ats_readiness_method": {
            "weights": {
                "sections": "25%",
                "contact_information": "20%",
                "readable_text": "20%",
                "measurable_results": "15%",
                "length": "10%",
                "formatting": "10%",
            },
            "components": ats["components"],
            "note": "A text-based checklist only; it cannot guarantee parsing by a particular ATS or assess visual layout, truthfulness, or hiring outcomes.",
        },
        "report_indicators": report_indicators,
        "checklist": ats_checklist,
        "missing_report": {
            "skills": missing_skills,
            "sections": ats["missing_sections"],
            "weak_points": ats["weak_points"],
            "top_fixes": fixes[:5],
        },
        "resume_summary": {
            "source_file": source_file,
            "extracted_characters": len(resume_text),
            "word_count": ats["word_count"],
            "source_text_retained": False,
        },
        "occupation_dataset": {
            "name": dataset["source"],
            "version": dataset["version"],
            "license": dataset["license"],
            "attribution": dataset["attribution"],
            "source_url": dataset["source_url"],
            "license_url": dataset["license_url"],
            "license_notice_url": dataset["license_notice_url"],
            "processing_note": dataset["processing_note"],
        },
        "privacy_notice": "Resume text is processed in memory for this request and is not saved by this endpoint.",
    }
