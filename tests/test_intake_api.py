from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from credilens_ai.api.app import app


class TestIntakeAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_get_intake_fields(self) -> None:
        resp = self.client.get("/api/intake/fields/BANKING/CREDIT")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["industry"], "BANKING")
        self.assertEqual(body["risk_type"], "CREDIT")
        self.assertEqual(len(body["fields"]), 6)

    def test_get_intake_fields_unknown_service_404(self) -> None:
        resp = self.client.get("/api/intake/fields/RETAIL/UNKNOWN")
        self.assertEqual(resp.status_code, 404)

    def test_answer_and_review_and_submit_credit(self) -> None:
        ans_resp = self.client.post(
            "/api/intake/answer/BANKING/CREDIT",
            json={
                "answers": {
                    "income": "$95,000",
                    "loan_amount": "30000",
                    "employment_years": "8",
                    "credit_history_length": "7",
                    "prior_default": "N",
                    "loan_purpose": "PERSONAL",
                }
            },
        )
        self.assertEqual(ans_resp.status_code, 200)
        mapped = {m["model_field"]: m for m in ans_resp.json()["mapped_values"]}
        self.assertEqual(mapped["income"]["value"], 95000)

        submit_resp = self.client.post(
            "/api/intake/submit/BANKING/CREDIT",
            json={
                "question_answers": {
                    "income": "$95,000",
                    "loan_amount": "30000",
                    "employment_years": "8",
                    "credit_history_length": "7",
                    "prior_default": "N",
                    "loan_purpose": "PERSONAL",
                }
            },
        )
        self.assertEqual(submit_resp.status_code, 200)
        result = submit_resp.json()
        self.assertIn("risk_probability", result)
        self.assertEqual(result["intake_summary"]["evidence_status"], "complete")

    def test_submit_equipment_blocked_without_sensors(self) -> None:
        resp = self.client.post(
            "/api/intake/submit/MANUFACTURING/EQUIPMENT",
            json={
                "question_answers": {
                    "machine_age": "2020",
                    "maintenance_history": "Current",
                    "operating_hours": "1000",
                }
            },
        )
        self.assertEqual(resp.status_code, 422)
        detail = resp.json()["detail"]
        self.assertEqual(detail["blocked_fields"], ["vibration", "temperature"])

    def test_extract_sarif_for_cyber(self) -> None:
        sarif_bytes = b'{"version": "2.1.0", "runs": [{"results": [{"level": "error"}, {"level": "warning"}]}]}'
        resp = self.client.post(
            "/api/intake/extract/IT/CYBER",
            files=[("files", ("scan.sarif", sarif_bytes, "application/json"))],
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        metrics = data["extraction"]["metrics"]
        self.assertEqual(metrics["vulnerabilities"]["value"], 2)
        self.assertEqual(metrics["critical_vulnerabilities"]["value"], 1)

    def test_extract_fraud_model_inputs_from_a_single_transaction_row(self) -> None:
        transaction_csv = b"step,type,amount\n100,TRANSFER,250.00\n"
        response = self.client.post(
            "/api/intake/extract/BANKING/FRAUD",
            files=[("files", ("transaction.csv", transaction_csv, "text/csv"))],
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        metrics = body["extraction"]["metrics"]
        self.assertEqual(metrics["transaction_step"]["value"], 100)
        self.assertEqual(metrics["transaction_amount"]["value"], 250.0)
        self.assertEqual(metrics["transaction_type"]["value"], "TRANSFER")
        self.assertTrue(body["review"]["ready_to_submit"])


if __name__ == "__main__":
    unittest.main()
