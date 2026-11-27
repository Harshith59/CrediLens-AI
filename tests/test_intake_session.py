from __future__ import annotations

import unittest

from src.crediens_ai.intake import FieldStatus, IntakeSession


class TestIntakeSession(unittest.TestCase):
    def setUp(self) -> None:
        self.session = IntakeSession()

    def test_complete_credit_via_questions(self) -> None:
        review = self.session.evaluate(
            "BANKING",
            "CREDIT",
            question_answers={
                "income": "$80,000",
                "loan_amount": "25000",
                "credit_history": "Excellent",
                "existing_debt": "5000",
                "employment_years": "6",
            },
        )
        self.assertTrue(review.ready_to_submit)
        self.assertEqual(review.evidence_status, "complete")
        self.assertEqual(review.missing_fields, [])
        self.assertEqual(review.blocked_fields, [])
        self.assertEqual(review.source_summary["question"], 5)

    def test_equipment_blocks_without_sensor_evidence(self) -> None:
        review = self.session.evaluate(
            "MANUFACTURING",
            "EQUIPMENT",
            question_answers={
                "machine_age": "2020",
                "maintenance_history": "Current",
                "operating_hours": "1500",
            },
            manual_overrides={"vibration": "2.0"},
        )
        self.assertFalse(review.ready_to_submit)
        self.assertEqual(review.evidence_status, "blocked")
        self.assertEqual(review.blocked_fields, ["vibration", "temperature"])
        self.assertTrue(any("cannot be entered manually" in w for w in review.warnings))

    def test_equipment_complete_with_extracted_sensors(self) -> None:
        review = self.session.evaluate(
            "MANUFACTURING",
            "EQUIPMENT",
            extracted_metrics={
                "vibration": {"value": 3.4, "evidence": [{"file": "scada.csv", "location": "row:2", "confidence": "high"}]},
                "temperature": {"value": 72.0, "evidence": [{"file": "scada.csv", "location": "row:2", "confidence": "high"}]},
            },
            question_answers={
                "machine_age": "2020",
                "maintenance_history": "Current",
                "operating_hours": "1500",
            },
        )
        self.assertTrue(review.ready_to_submit)
        self.assertEqual(review.evidence_status, "complete")
        self.assertEqual(review.source_summary, {"document": 2, "question": 3, "manual": 0})
        vib = next(f for f in review.fields if f.model_field == "vibration")
        self.assertEqual(vib.status, FieldStatus.CONFIRMED)
        self.assertIn("scada.csv", vib.source_label or "")


if __name__ == "__main__":
    unittest.main()
