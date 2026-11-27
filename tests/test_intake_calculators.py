from __future__ import annotations

import unittest

from src.crediens_ai.intake import (
    analyze_issue_csv,
    analyze_scada_csv,
    analyze_supply_chain_csv,
    get_intake_config,
    parse_auth_log,
    parse_vulnerability_csv,
)


class TestIntakeCalculators(unittest.TestCase):
    def test_issue_csv_requires_severity_mapping(self) -> None:
        csv_bytes = (
            "Issue Type,Status,Priority\n"
            "Bug,Open,P0\n"
            "Bug,In Progress,High\n"
            "Bug,Done,Critical\n"
            "Task,To Do,Medium\n"
        ).encode("utf-8")
        res = analyze_issue_csv(csv_bytes, "jira.csv")
        self.assertEqual(res.bug_count, 2)
        self.assertEqual(res.pending_tasks, 3)
        self.assertIsNone(res.critical_bugs)
        self.assertTrue(res.requires_severity_mapping)
        self.assertEqual(set(res.available_severities), {"P0", "High"})

        approved = analyze_issue_csv(csv_bytes, "jira.csv", approved_critical_severities=["P0"])
        self.assertEqual(approved.critical_bugs, 1)
        self.assertFalse(approved.requires_severity_mapping)

    def test_vulnerability_csv_and_auth_log(self) -> None:
        vuln_csv = (
            "Plugin,Severity,Host\n"
            "101,Critical,web1\n"
            "102,High,web1\n"
            "103,Info,web2\n"
        ).encode("utf-8")
        v = parse_vulnerability_csv(vuln_csv, "nessus.csv")
        self.assertEqual(v.vulnerabilities, 2)
        self.assertEqual(v.critical_vulnerabilities, 1)

        auth_log = (
            "Nov 27 01:00:01 sshd: Failed password for invalid user admin\n"
            "Nov 27 01:00:02 sshd: Accepted publickey for deploy\n"
            "Nov 27 01:00:05 winlog: EventID=4625 Logon Failure\n"
        ).encode("utf-8")
        a = parse_auth_log(auth_log, "auth.log")
        self.assertEqual(a.failed_logins, 2)

    def test_scada_time_series_unit_conversion(self) -> None:
        scada_csv = (
            "timestamp,rms_vibration_mms,bearing_temp_f\n"
            "2026-11-01T00:00:00Z,2.1,158.0\n"
            "2026-11-01T01:00:00Z,4.8,176.0\n"
        ).encode("utf-8")
        res = analyze_scada_csv(scada_csv, "scada.csv")
        self.assertEqual(res.vibration, 4.8)
        self.assertEqual(res.temperature, 80.0)
        self.assertIn("°F -> °C", res.temperature_trace or "")

    def test_supply_chain_csv_aggregation(self) -> None:
        sc_csv = (
            "supplier,spend,delay_days,current_stock,target_stock\n"
            "Acme,3000,0,80,100\n"
            "Acme,3000,4,80,100\n"
            "Beta,4000,0,100,100\n"
        ).encode("utf-8")
        res = analyze_supply_chain_csv(sc_csv, "po.csv")
        self.assertAlmostEqual(res.supplier_reliability or 0, 66.67, places=2)
        self.assertAlmostEqual(res.delivery_delay or 0, 1.33, places=2)
        self.assertAlmostEqual(res.supplier_concentration or 0, 60.0, places=2)
        self.assertAlmostEqual(res.inventory_level or 0, 86.67, places=2)

    def test_it_operational_registered(self) -> None:
        fields = get_intake_config("IT", "OPERATIONAL")
        self.assertEqual(len(fields), 7)


if __name__ == "__main__":
    unittest.main()
