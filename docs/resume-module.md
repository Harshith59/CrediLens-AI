# Resume check

The public resume check accepts a PDF or DOCX upload, or pasted resume text, and a user-entered job title. PDF and DOCX text are read with the existing local parsers. Resume text and files are handled in memory and are not saved by this endpoint.

## Scores and weights

Neither score is an accuracy measure, hiring prediction, or guarantee of ATS parsing.

### Match score

- The processed local copy contains O*NET occupation titles and reported titles, essential and transferable skill ratings, and in-demand software examples.
- O*NET importance ratings (Scale ID `IM`) of 4.0 or above form the **core** skill group. Ratings from 3.0 to below 4.0 form the **supporting** group. Software examples flagged `In Demand=Y` form the technology group. These are CrediLens processing tiers, not categories claimed by O*NET.
- With an occupation profile, core skills contribute 70%, supporting skills 20%, and in-demand software skills 10%. If a group has no entries, the remaining group weights are normalized.
- A pasted job description overrides all occupation-profile requirements. Recognized O*NET skills in the description are equally weighted. If no skills are recognized, the match score is 0; profile skills are not substituted.
- Skill aliases normalize common equivalents such as JS/JavaScript, CRM/customer relationship management, and customer support/customer service.
- The result lists matching and missing skills and reports the nearest occupation title for unknown job titles. Similarity indicates text similarity only; users should confirm the suggested role.

### ATS-readiness score

| Checklist item | Weight | Basis |
| --- | ---: | --- |
| Sections | 25% | Summary, experience, education, skills, and projects; 5 points each |
| Contact information | 20% | Email and phone number; 10 points each |
| Readable text | 20% | Extracted text length and a simple readable-character ratio |
| Measurable results | 15% | Up to 5 points for each paired measurable result and impact verb |
| Length | 10% | Word-count bands; 250–1,200 words receive full points |
| Formatting | 10% | Clear section headings and simple bullet points |

This is a text-only checklist. It cannot evaluate visual layout, verify the truth of claims, or guarantee parsing by a particular ATS.

## Occupation data and attribution

The processed local copy is `data/onet_roles.json`. It was derived from the English O*NET 31.0 Database CSV files for occupation data, sample reported titles, essential skills, transferable skills, and software skills. The processor retains occupation identifiers and titles, reported titles, skill labels, derived skill groups, and source importance ratings.

Attribution: **This page includes information from the O\*NET 31.0 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). O\*NET® is a trademark of USDOL/ETA. CrediLens has modified and processed occupation titles, reported titles, skill ratings, and in-demand software examples; USDOL/ETA has not approved, endorsed, or tested these modifications.**

See the [O\*NET Database](https://www.onetcenter.org/database.html) and its [database license](https://www.onetcenter.org/license_db.html).

## API

- `GET /api/resume/roles?q=<title>` returns local occupation suggestions for autocomplete.
- `POST /api/resume/check` accepts multipart form fields `job_title`, optional `job_description`, and either `resume_file` (PDF/DOCX) or `resume_text`.

The report includes the two scores, their weights, role-match details and O*NET-SOC code, matched and missing skills, source importance ratings, ATS checklist components, pass/fail checks, weak points, and up to five suggested fixes.

The dashboard uses the same report shell and score-gauge component as risk reports. Its radar chart shows synonym-aware skills coverage, exact phrase coverage, the existing formatting checklist, and whether Experience and Projects headings were found; the last two axes do not rate experience or project quality. The missing-skill bar chart plots source O*NET importance ratings (1–5); in-demand software examples have no numeric importance rating and are shown separately. Pasted job-description skills have no O*NET importance rating, so the chart displays an explanatory empty state. Both charts have accessible data tables when the chart library is unavailable.
