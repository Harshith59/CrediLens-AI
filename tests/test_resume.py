import io
import unittest

from docx import Document
from fastapi.testclient import TestClient

from credilens_ai.api.app import app
from credilens_ai.resume import (
    _skill_is_present,
    check_resume,
    load_occupation_data,
    suggest_roles,
)


def _docx(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def _pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, content in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + content + b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(output)


class ResumeScoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.role = next(
            role for role in load_occupation_data()["roles"]
            if role["title"].casefold() == "software developers"
        )
        self.skill = next(iter(self.role["core_skills"]))

    def tearDown(self) -> None:
        self.client.close()

    def test_role_autocomplete_uses_processed_occupation_copy(self) -> None:
        response = self.client.get("/api/resume/roles", params={"q": "softw"})

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIn("Software Developers", [item["title"] for item in body["suggestions"]])
        self.assertIn("Creative Commons Attribution 4.0", body["occupation_dataset"]["license"])
        self.assertIn("U.S. Department of Labor", body["occupation_dataset"]["attribution"])

    def test_match_score_uses_skill_synonyms_and_job_description_override(self) -> None:
        self.assertTrue(_skill_is_present("Built features with JS", "JavaScript"))
        result = check_resume(
            job_title="Software developer",
            job_description=f"Required skill: {self.skill}",
            resume_text=f"Experience\nUsed {self.skill} on a production project.",
        )

        self.assertEqual(result["requirements_source"], "job_description")
        self.assertEqual(result["job_description_requirements_found"], 1)
        self.assertEqual(result["match_score"], 100)
        self.assertEqual(result["skills"]["required"], [self.skill])
        self.assertIn("match score", result["match_score_method"]["note"].casefold())
        self.assertEqual(result["match_score_method"]["weights"], {"job_description_skills": "100%"})

    def test_unknown_title_uses_nearest_role_and_requires_confirmation(self) -> None:
        result = check_resume(
            job_title="software developerr",
            resume_text="Skills\nPython",
        )

        self.assertFalse(result["role_match"]["exact"])
        self.assertTrue(result["role_match"]["requires_confirmation"])
        self.assertGreater(result["role_match"]["similarity"], 50)
        self.assertEqual(result["role_match"]["title"], "Software Developers")

    def test_job_description_without_recognized_catalogue_skills_does_not_fall_back(self) -> None:
        result = check_resume(
            job_title="Software developer",
            job_description="An unusual requirement not represented in the occupation catalogue.",
            resume_text="Experience\nI did work.",
        )

        self.assertEqual(result["requirements_source"], "job_description")
        self.assertEqual(result["job_description_requirements_found"], 0)
        self.assertEqual(result["match_score"], 0)
        self.assertEqual(result["skills"]["required"], [])

    def test_ats_readiness_lists_missing_sections_and_weighted_components(self) -> None:
        result = check_resume(
            job_title="Software developer",
            resume_text="Contact: person@example.com\nExperience\nDelivered 5 projects and reduced cost by 20%.",
        )

        self.assertGreaterEqual(result["ats_readiness_score"], 0)
        self.assertLessEqual(result["ats_readiness_score"], 100)
        self.assertIn("education", result["missing_report"]["sections"])
        self.assertLessEqual(len(result["missing_report"]["top_fixes"]), 5)
        self.assertEqual(sum(int(weight.rstrip("%")) for weight in result["ats_readiness_method"]["weights"].values()), 100)
        self.assertIn("formatting", result["ats_readiness_method"]["components"])
        self.assertEqual(
            set(result["report_indicators"]),
            {"skills", "keywords", "formatting", "experience", "projects"},
        )
        self.assertTrue(all(0 <= item["score"] <= 100 for item in result["report_indicators"].values()))
        self.assertTrue(all(isinstance(item["passed"], bool) for item in result["checklist"]))
        self.assertIn(self.skill, result["skills"]["importance"])
        self.assertFalse(result["resume_summary"]["source_text_retained"])


class ResumeApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.role = next(
            role for role in load_occupation_data()["roles"]
            if role["title"].casefold() == "software developers"
        )
        self.resume_text = (
            "Jordan Example\njordan@example.com\n+1 212 555 0199\n"
            "Summary\nExperienced software developer\nSkills\n"
            + self.role["core_skills"][0]
            + "\nExperience\nDelivered 4 projects and improved performance by 25%.\n"
            "Education\nBachelor degree\nProjects\nBuilt a tool."
        )

    def tearDown(self) -> None:
        self.client.close()

    def test_post_check_extracts_docx_and_does_not_echo_resume_text(self) -> None:
        response = self.client.post(
            "/api/resume/check",
            data={"job_title": "Software developer"},
            files={"resume_file": ("resume.docx", _docx(self.resume_text), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["resume_summary"]["source_file"], "resume.docx")
        self.assertGreater(result["match_score"], 0)
        self.assertEqual(result["role_match"]["code"], self.role["id"])
        self.assertIn("importance", result["skills"])
        self.assertIn("ats_readiness_score", result)
        self.assertNotIn("Jordan Example", response.text)

    def test_post_check_extracts_pdf_text(self) -> None:
        response = self.client.post(
            "/api/resume/check",
            data={"job_title": "Software developer"},
            files={"resume_file": ("resume.pdf", _pdf("Experience. " + self.role["core_skills"][0]), "application/pdf")},
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["resume_summary"]["source_file"], "resume.pdf")

    def test_post_check_rejects_unsupported_and_invalid_files(self) -> None:
        unsupported = self.client.post(
            "/api/resume/check",
            data={"job_title": "Software developer"},
            files={"resume_file": ("resume.txt", b"Resume text", "text/plain")},
        )
        invalid_pdf = self.client.post(
            "/api/resume/check",
            data={"job_title": "Software developer"},
            files={"resume_file": ("resume.pdf", b"not a PDF", "application/pdf")},
        )

        self.assertEqual(unsupported.status_code, 415)
        self.assertEqual(invalid_pdf.status_code, 400)

    def test_post_check_accepts_pasted_resume_and_description_override(self) -> None:
        response = self.client.post(
            "/api/resume/check",
            data={
                "job_title": "Software developer",
                "resume_text": self.resume_text,
                "job_description": f"Requirements: {self.role['core_skills'][0]}",
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["requirements_source"], "job_description")
        self.assertEqual(response.json()["match_score"], 100)

    def test_post_check_requires_resume_and_rejects_file_plus_text(self) -> None:
        missing = self.client.post("/api/resume/check", data={"job_title": "Software developer"})
        conflict = self.client.post(
            "/api/resume/check",
            data={"job_title": "Software developer", "resume_text": "Resume text"},
            files={"resume_file": ("resume.docx", _docx("Resume file"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )

        self.assertEqual(missing.status_code, 422)
        self.assertEqual(conflict.status_code, 422)

    def test_dashboard_exposes_resume_module_and_privacy_note(self) -> None:
        response = self.client.get("/dashboard")

        self.assertEqual(response.status_code, 200)
        self.assertIn('data-panel="resume"', response.text)
        self.assertIn('id="resume-upload-dropzone"', response.text)
        self.assertIn('id="resume-job-title"', response.text)
        self.assertIn("/api/resume/roles?q=", response.text)
        self.assertIn("/api/resume/check", response.text)
        self.assertIn("processed for this request only", response.text)
        self.assertIn("createSharedReport", response.text)
        self.assertIn("createSharedScoreGauge", response.text)
        self.assertIn("Missing skills by O*NET importance", response.text)
        self.assertIn("Pass/fail checklist", response.text)
        self.assertIn("resume-radar-frame", response.text)


if __name__ == "__main__":
    unittest.main()
