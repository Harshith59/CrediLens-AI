from __future__ import annotations

import unittest

from credilens_ai.intake import FieldStatus, IntakeSession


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
                "employment_years": "6",
                "credit_history_length": "10",
                "prior_default": "N",
                "loan_purpose": "PERSONAL",
            },
        )
        self.assertTrue(review.ready_to_submit)
        self.assertEqual(review.evidence_status, "complete")
        self.assertEqual(review.missing_fields, [])
        self.assertEqual(review.blocked_fields, [])
        self.assertEqual(review.source_summary["question"], 6)
        self.assertEqual(
            set(review.model_input),
            {
                "income",
                "loan_amount",
                "employment_years",
                "credit_history_length",
                "prior_default",
                "loan_purpose",
            },
        )

    def test_credit_blocks_unknown_required_model_features(self) -> None:
        review = self.session.evaluate(
            "BANKING",
            "CREDIT",
            question_answers={
                "income": "80000",
                "loan_amount": "25000",
                "employment_years": "6",
                "prior_default": "N",
                "loan_purpose": "PERSONAL",
            },
        )
        self.assertFalse(review.ready_to_submit)
        self.assertEqual(review.missing_fields, ["credit_history_length"])

    def test_fraud_blocks_without_dataset_specific_step_evidence(self) -> None:
        review = self.session.evaluate(
            "BANKING",
            "FRAUD",
            question_answers={
                "transaction_amount": "125",
                "transaction_type": "TRANSFER",
            },
        )
        self.assertFalse(review.ready_to_submit)
        self.assertEqual(review.blocked_fields, ["transaction_step"])
        self.assertNotIn("anomaly_score", review.model_input)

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
