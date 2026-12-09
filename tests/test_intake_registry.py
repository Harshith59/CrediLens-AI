from __future__ import annotations

import unittest

from credilens_ai.intake import (
    INTAKE_REGISTRY,
    FieldAccessibility,
    InputType,
    get_blocked_fields,
    get_field_config,
    get_intake_config,
    is_complete_assessment_possible,
)


class TestIntakeRegistry(unittest.TestCase):
    def test_all_configured_services_registered(self) -> None:
        expected = {
            ("BANKING", "CREDIT"),
            ("BANKING", "FRAUD"),
            ("IT", "PROJECT"),
            ("IT", "CYBER"),
            ("IT", "OPERATIONAL"),
            ("MANUFACTURING", "EQUIPMENT"),
            ("MANUFACTURING", "SUPPLY_CHAIN"),
        }
        self.assertEqual(set(INTAKE_REGISTRY.keys()), expected)

    def test_case_insensitive_lookup(self) -> None:
        fields = get_intake_config("banking", "credit")
        self.assertEqual(len(fields), 6)
        cfg = get_field_config("manufacturing", "equipment", "vibration")
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.accessibility, FieldAccessibility.TECHNICAL_EVIDENCE_ONLY)

    def test_hard_blocked_fields_are_readonly_with_blocker_message(self) -> None:
        for (industry, risk_type), configs in INTAKE_REGISTRY.items():
            for cfg in configs:
                if cfg.accessibility in (
                    FieldAccessibility.TECHNICAL_EVIDENCE_ONLY,
                    FieldAccessibility.CANNOT_BE_INVENTED,
                ):
                    self.assertEqual(
                        cfg.input_type,
                        InputType.READONLY,
                        f"{industry}/{risk_type}/{cfg.model_field} must be READONLY",
                    )
                    self.assertTrue(
                        bool(cfg.blocker_message),
                        f"{industry}/{risk_type}/{cfg.model_field} needs a blocker_message",
                    )

    def test_blocked_fields_helper(self) -> None:
        # IT/CYBER technical fields have partial_ok=True, so hard-blocked list is empty
        self.assertEqual(get_blocked_fields("IT", "CYBER"), [])
        equip_blocked = {c.model_field for c in get_blocked_fields("MANUFACTURING", "EQUIPMENT")}
        self.assertEqual(equip_blocked, {"vibration", "temperature"})
        fraud_blocked = {c.model_field for c in get_blocked_fields("BANKING", "FRAUD")}
        self.assertEqual(fraud_blocked, {"transaction_step"})
        self.assertEqual(get_blocked_fields("BANKING", "CREDIT"), [])

    def test_credit_and_fraud_intake_fields_match_model_features(self) -> None:
        expected = {
            ("BANKING", "CREDIT"): {
                "income",
                "loan_amount",
                "employment_years",
                "credit_history_length",
                "prior_default",
                "loan_purpose",
            },
            ("BANKING", "FRAUD"): {
                "transaction_step",
                "transaction_amount",
                "transaction_type",
            },
        }
        for (industry, risk_type), features in expected.items():
            with self.subTest(service=(industry, risk_type)):
                self.assertEqual(
                    {field.model_field for field in get_intake_config(industry, risk_type)},
                    features,
                )

    def test_complete_assessment_possible(self) -> None:
        self.assertFalse(
            is_complete_assessment_possible("MANUFACTURING", "EQUIPMENT", {"machine_age", "vibration"})
        )
        self.assertTrue(
            is_complete_assessment_possible("MANUFACTURING", "EQUIPMENT", {"vibration", "temperature"})
        )


if __name__ == "__main__":
    unittest.main()
