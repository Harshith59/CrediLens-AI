import unittest

from src.crediens_ai.modules.manufacturing import ManufacturingRiskModule
from src.crediens_ai.risk.engine import RiskAssessmentEngine


class ManufacturingModuleTests(unittest.TestCase):
    def test_equipment_scoring_and_band(self):
        payload = {
            "machine_age": 8,
            "vibration": 7,
            "temperature": 6,
            "maintenance_history": "Overdue",
            "operating_hours": 9000,
        }
        score = ManufacturingRiskModule.score_equipment(payload)
        self.assertEqual(score, 1.0)
        self.assertEqual(ManufacturingRiskModule.risk_band(score), "HIGH")

    def test_required_features_are_present(self):
        self.assertIn("machine_age", ManufacturingRiskModule.required_features())
        self.assertIn("maintenance_history", ManufacturingRiskModule.required_features())

    def test_equipment_formula_is_shared_by_the_risk_engine(self):
        data = {
            "machine_age": 8,
            "vibration": 2,
            "temperature": 10,
            "maintenance_history": "Late",
            "operating_hours": 1000,
        }
        expected = 0.76
        engine = RiskAssessmentEngine()
        self.addCleanup(engine.close)

        module_score = ManufacturingRiskModule.score_equipment(data)
        result = engine.evaluate({
            "industry": "MANUFACTURING",
            "risk_type": "EQUIPMENT",
            "data": data,
        }, persist_audit=False)

        self.assertEqual(module_score, expected)
        self.assertEqual(result["risk_probability"], module_score)
        self.assertEqual(result["risk_level"], ManufacturingRiskModule.risk_band(module_score))

    def test_equipment_category_boundaries_match_module_policy(self):
        self.assertEqual(ManufacturingRiskModule.risk_band(0.2), "LOW")
        self.assertEqual(ManufacturingRiskModule.risk_band(0.2001), "MEDIUM")
        self.assertEqual(ManufacturingRiskModule.risk_band(0.5), "MEDIUM")
        self.assertEqual(ManufacturingRiskModule.risk_band(0.5001), "HIGH")

    def test_equipment_validation_requires_supported_values(self):
        engine = RiskAssessmentEngine()
        self.addCleanup(engine.close)
        data = {
            "machine_age": 8,
            "vibration": 2,
            "temperature": 10,
            "maintenance_history": "Late",
            "operating_hours": 1000,
        }

        missing = engine.evaluate({
            "industry": "MANUFACTURING",
            "risk_type": "EQUIPMENT",
            "data": {key: value for key, value in data.items() if key != "vibration"},
        })
        invalid_category = engine.evaluate({
            "industry": "MANUFACTURING",
            "risk_type": "EQUIPMENT",
            "data": {**data, "maintenance_history": "Missed"},
        })
        negative = engine.evaluate({
            "industry": "MANUFACTURING",
            "risk_type": "EQUIPMENT",
            "data": {**data, "machine_age": -1},
        })
        non_finite = engine.evaluate({
            "industry": "MANUFACTURING",
            "risk_type": "EQUIPMENT",
            "data": {**data, "vibration": float("inf")},
        })

        self.assertEqual(missing["status"], "INVALID_INPUT")
        self.assertIn("Missing required fields", missing["errors"][0])
        self.assertIn("maintenance_history must be one of", invalid_category["errors"][0])
        self.assertIn("machine_age must be at least 0", negative["errors"][0])
        self.assertIn("vibration must be a finite number", non_finite["errors"][0])


if __name__ == "__main__":
    unittest.main()
