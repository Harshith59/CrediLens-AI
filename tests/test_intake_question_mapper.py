from __future__ import annotations

import unittest
from datetime import date, timedelta

from credilens_ai.intake import QuestionMapper


class TestQuestionMapper(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = QuestionMapper()

    def test_banking_credit_mapping(self) -> None:
        results = self.mapper.map_answers("BANKING", "CREDIT", {
            "income": "$90,000",
            "loan_amount": "50k",
            "employment_years": "7",
            "credit_history_length": "12",
            "prior_default": "n",
            "loan_purpose": "personal",
        })
        by_field = {r.model_field: r for r in results}
        self.assertTrue(all(r.is_valid for r in results))
        self.assertEqual(by_field["income"].value, 90000)
        self.assertEqual(by_field["loan_amount"].value, 50000)
        self.assertEqual(by_field["employment_years"].value, 7)
        self.assertEqual(by_field["credit_history_length"].value, 12)
        self.assertEqual(by_field["prior_default"].value, "N")
        self.assertEqual(by_field["loan_purpose"].value, "PERSONAL")

    def test_year_to_machine_age_transform(self) -> None:
        target_year = date.today().year - 5
        results = self.mapper.map_answers("MANUFACTURING", "EQUIPMENT", {
            "machine_age": str(target_year),
            "maintenance_history": "late",
            "operating_hours": "4200",
        })
        by_field = {r.model_field: r for r in results}
        self.assertTrue(by_field["machine_age"].is_valid)
        self.assertEqual(by_field["machine_age"].value, 5)
        self.assertIn("year(s) old", by_field["machine_age"].computation_trace or "")
        self.assertEqual(by_field["maintenance_history"].value, "Late")

    def test_readonly_fields_are_skipped(self) -> None:
        results = self.mapper.map_answers("MANUFACTURING", "EQUIPMENT", {
            "vibration": "12.5",
            "temperature": "90",
        })
        self.assertEqual(results, [])

    def test_date_to_patch_age_days(self) -> None:
        ten_days_ago = (date.today() - timedelta(days=10)).isoformat()
        results = self.mapper.map_answers("IT", "CYBER", {
            "patch_age": ten_days_ago,
            "mfa_coverage": "85%",
        })
        by_field = {r.model_field: r for r in results}
        self.assertEqual(by_field["patch_age"].value, 10)
        self.assertEqual(by_field["mfa_coverage"].value, 85.0)

    def test_invalid_or_blank_answers_never_invent_defaults(self) -> None:
        results = self.mapper.map_answers("BANKING", "CREDIT", {
            "income": "",
            "employment_years": "999",
        })
        for r in results:
            self.assertFalse(r.is_valid)
            self.assertIsNone(r.value)


if __name__ == "__main__":
    unittest.main()
