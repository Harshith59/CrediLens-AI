from __future__ import annotations

import unittest

from scripts.generate_staff_keys import build_staff_key_config


class TestStaffKeySetup(unittest.TestCase):
    def test_builds_valid_analyst_config(self) -> None:
        key, config = build_staff_key_config(
            role="analyst",
            subject="risk-team",
            tenant_id="team-a",
            key="a" * 48,
        )
        self.assertEqual(len(key), 48)
        self.assertEqual(
            config[key],
            {"role": "analyst", "subject": "risk-team", "tenant_id": "team-a"},
        )

    def test_rejects_short_explicit_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 32"):
            build_staff_key_config(
                role="analyst",
                subject="risk-team",
                tenant_id="team-a",
                key="too-short",
            )

    def test_rejects_blank_identity(self) -> None:
        with self.assertRaisesRegex(ValueError, "subject cannot be blank"):
            build_staff_key_config(
                role="analyst",
                subject=" ",
                tenant_id="team-a",
                key="a" * 48,
            )


if __name__ == "__main__":
    unittest.main()
