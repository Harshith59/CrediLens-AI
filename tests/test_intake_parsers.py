from __future__ import annotations

import json
import unittest
from datetime import date, timedelta

try:
    from src.crediens_ai.intake.lcov_parser import (
        _MAX_LCOV_BYTES,
        _MAX_XML_BYTES,
        CoverageParseResult,
        parse_coverage_report,
    )
    from src.crediens_ai.intake.sarif_parser import (
        _MAX_SARIF_BYTES,
        SarifParseResult,
        parse_sarif,
    )
    from src.crediens_ai.intake.transaction_analyzer import (
        _MAX_TRANSACTION_BYTES,
        TransactionAnalysisResult,
        _parse_amount,
        _parse_date,
        analyze_transaction_csv,
    )
except ImportError:
    from crediens_ai.intake.lcov_parser import (
        _MAX_LCOV_BYTES,
        _MAX_XML_BYTES,
        CoverageParseResult,
        parse_coverage_report,
    )
    from crediens_ai.intake.sarif_parser import (
        _MAX_SARIF_BYTES,
        SarifParseResult,
        parse_sarif,
    )
    from crediens_ai.intake.transaction_analyzer import (
        _MAX_TRANSACTION_BYTES,
        TransactionAnalysisResult,
        _parse_amount,
        _parse_date,
        analyze_transaction_csv,
    )


class TestSarifParser(unittest.TestCase):
    """Test suite for SARIF 2.1 vulnerability report parser."""

    def test_sarif_empty_runs(self) -> None:
        raw = json.dumps({"version": "2.1.0", "runs": []}).encode("utf-8")
        result = parse_sarif(raw, "scan.sarif")
        self.assertEqual(result.vulnerabilities, 0)
        self.assertEqual(result.critical_vulnerabilities, 0)
        self.assertEqual(result.total_runs, 0)
        self.assertEqual(result.total_results_scanned, 0)
        self.assertEqual(result.skipped_runs, 0)
        self.assertEqual(result.tool_names, [])

    def test_sarif_simple_findings(self) -> None:
        data = {
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {"driver": {"name": "Snyk"}},
                    "results": [
                        {"level": "warning", "message": {"text": "Minor flaw 1"}},
                        {"level": "warning", "message": {"text": "Minor flaw 2"}},
                        {"level": "error", "message": {"text": "SQL Injection"}},
                    ],
                }
            ],
        }
        result = parse_sarif(json.dumps(data).encode("utf-8"), "snyk.sarif")
        self.assertEqual(result.vulnerabilities, 3)
        self.assertEqual(result.critical_vulnerabilities, 1)
        self.assertEqual(result.total_runs, 1)
        self.assertEqual(result.tool_names, ["Snyk"])

    def test_sarif_kind_filtering(self) -> None:
        data = {
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {"driver": {"name": "CodeQL"}},
                    "results": [
                        {"kind": "pass", "level": "none"},
                        {"kind": "notApplicable", "level": "none"},
                        {"kind": "informational", "level": "note"},
                        {"kind": "open", "level": "warning"},
                        {"kind": "fail", "level": "error"},
                        {"level": "warning"},  # kind absent -> counted by default
                    ],
                }
            ],
        }
        result = parse_sarif(json.dumps(data).encode("utf-8"), "codeql.sarif")
        # pass, notApplicable, informational skipped; open, fail, absent counted
        self.assertEqual(result.vulnerabilities, 3)
        self.assertEqual(result.critical_vulnerabilities, 1)

    def test_sarif_critical_severity_property(self) -> None:
        data = {
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {"driver": {"name": "Trivy"}},
                    "results": [
                        {"level": "warning", "properties": {"severity": "CRITICAL"}},
                        {"level": "note", "properties": {"severity": "high"}},
                        {"level": "warning", "properties": {"severity": "error"}},
                        {"level": "note", "properties": {"severity": "blocker"}},
                        {"level": "note", "properties": {"severity": "low"}},
                        {"level": "warning", "properties": {"security-severity": "8.5"}},
                    ],
                }
            ],
        }
        result = parse_sarif(json.dumps(data).encode("utf-8"), "trivy.sarif")
        self.assertEqual(result.vulnerabilities, 6)
        self.assertEqual(result.critical_vulnerabilities, 5)

    def test_sarif_malformed_json_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_sarif(b"{malformed json...", "broken.sarif")

    def test_sarif_missing_runs_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_sarif(b'{"version": "2.1.0"}', "noruns.sarif")

    def test_sarif_exceeding_size_limit_raises(self) -> None:
        oversized = b" " * (_MAX_SARIF_BYTES + 1024)
        with self.assertRaises(ValueError):
            parse_sarif(oversized, "huge.sarif")

    def test_sarif_multi_run_summed(self) -> None:
        data = {
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {"driver": {"name": "ToolA"}},
                    "results": [
                        {"level": "warning"},
                        {"level": "error"},
                    ],
                },
                {
                    "tool": {"driver": {"name": "ToolB"}},
                    "results": [
                        {"level": "warning"},
                        {"level": "warning"},
                        {"level": "error"},
                    ],
                },
            ],
        }
        result = parse_sarif(json.dumps(data).encode("utf-8"), "multi.sarif")
        self.assertEqual(result.total_runs, 2)
        self.assertEqual(result.vulnerabilities, 5)
        self.assertEqual(result.critical_vulnerabilities, 2)
        self.assertEqual(result.tool_names, ["ToolA", "ToolB"])

    def test_sarif_max_runs_limit(self) -> None:
        data = {
            "version": "2.1.0",
            "runs": [
                {"tool": {"driver": {"name": f"Tool_{i}"}}, "results": [{"level": "warning"}]}
                for i in range(25)
            ],
        }
        result = parse_sarif(json.dumps(data).encode("utf-8"), "many_runs.sarif")
        self.assertEqual(result.total_runs, 25)
        self.assertEqual(result.skipped_runs, 5)
        self.assertEqual(result.vulnerabilities, 20)
        self.assertTrue(len(result.parse_warnings) > 0)

    def test_sarif_malformed_results_skipped(self) -> None:
        data = {
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {"driver": {"name": "ResilientScanner"}},
                    "results": [
                        "not-a-dict",
                        12345,
                        {"level": "error"},
                    ],
                }
            ],
        }
        result = parse_sarif(json.dumps(data).encode("utf-8"), "resilient.sarif")
        self.assertEqual(result.vulnerabilities, 1)
        self.assertEqual(result.critical_vulnerabilities, 1)
        self.assertTrue(len(result.parse_warnings) >= 2)


class TestLcovParser(unittest.TestCase):
    """Test suite for LCOV and Cobertura XML coverage parser."""

    def test_lcov_simple(self) -> None:
        content = (
            "TN:\n"
            "SF:/src/app.py\n"
            "DA:1,1\n"
            "DA:2,1\n"
            "LF:100\n"
            "LH:85\n"
            "end_of_record\n"
        ).encode("utf-8")
        result = parse_coverage_report(content, "coverage.info")
        self.assertEqual(result.coverage_percent, 85.0)
        self.assertEqual(result.lines_covered, 85)
        self.assertEqual(result.lines_total, 100)
        self.assertEqual(result.format_detected, "lcov")

    def test_lcov_multiple_source_files(self) -> None:
        content = (
            "SF:module_a.py\nLF:60\nLH:45\nend_of_record\n"
            "SF:module_b.py\nLF:40\nLH:35\nend_of_record\n"
        ).encode("utf-8")
        result = parse_coverage_report(content, "lcov.info")
        self.assertEqual(result.lines_covered, 80)
        self.assertEqual(result.lines_total, 100)
        self.assertEqual(result.coverage_percent, 80.0)

    def test_lcov_zero_lines(self) -> None:
        content = "SF:empty.py\nLF:0\nLH:0\nend_of_record\n".encode("utf-8")
        result = parse_coverage_report(content, "coverage.lcov")
        self.assertEqual(result.coverage_percent, 0.0)
        self.assertEqual(result.lines_covered, 0)
        self.assertEqual(result.lines_total, 0)

    def test_lcov_invalid_or_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_coverage_report(b"", "empty.info")
        with self.assertRaises(ValueError):
            parse_coverage_report(b"arbitrary text without lf/lh", "coverage.info")

    def test_lcov_exceeding_size_limit_raises(self) -> None:
        oversized = b"LF:10\n" * ((_MAX_LCOV_BYTES // 6) + 100)
        with self.assertRaises(ValueError):
            parse_coverage_report(oversized, "big.info")


class TestCoberturaXmlParser(unittest.TestCase):
    """Test suite for Cobertura XML format."""

    def test_cobertura_line_rate(self) -> None:
        xml_content = b'<coverage line-rate="0.85"></coverage>'
        result = parse_coverage_report(xml_content, "cobertura.xml")
        self.assertEqual(result.coverage_percent, 85.0)
        self.assertEqual(result.format_detected, "cobertura_xml")

    def test_cobertura_lines_covered_valid(self) -> None:
        xml_content = b'<coverage lines-covered="85" lines-valid="100"></coverage>'
        result = parse_coverage_report(xml_content, "coverage.xml")
        self.assertEqual(result.coverage_percent, 85.0)
        self.assertEqual(result.lines_covered, 85)
        self.assertEqual(result.lines_total, 100)

    def test_cobertura_malformed_xml_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_coverage_report(b'<coverage line-rate="0.85"', "bad.xml")

    def test_cobertura_line_rate_clamping(self) -> None:
        xml_high = b'<coverage line-rate="1.5"></coverage>'
        res_high = parse_coverage_report(xml_high, "high.xml")
        self.assertEqual(res_high.coverage_percent, 100.0)

        xml_low = b'<coverage line-rate="-0.2"></coverage>'
        res_low = parse_coverage_report(xml_low, "low.xml")
        self.assertEqual(res_low.coverage_percent, 0.0)

    def test_cobertura_nested_coverage(self) -> None:
        xml_nested = (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<report>\n'
            b'  <coverage line-rate="0.92" lines-covered="92" lines-valid="100"/>\n'
            b'</report>'
        )
        result = parse_coverage_report(xml_nested, "nested.xml")
        self.assertEqual(result.coverage_percent, 92.0)
        self.assertEqual(result.lines_covered, 92)
        self.assertEqual(result.lines_total, 100)

    def test_cobertura_missing_attributes_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_coverage_report(b"<coverage></coverage>", "empty_cov.xml")

    def test_cobertura_exceeding_size_limit_raises(self) -> None:
        oversized = b"<" * (_MAX_XML_BYTES + 1024)
        with self.assertRaises(ValueError):
            parse_coverage_report(oversized, "huge.xml")


class TestTransactionAnalyzer(unittest.TestCase):
    """Test suite for CSV transaction analyzer."""

    def test_transaction_csv_basic(self) -> None:
        csv_data = (
            "date,amount,description\n"
            "2023-10-01,100.50,Supplier A\n"
            "2023-10-15,450.00,Supplier B\n"
            "2023-10-25,25.00,Supplier C\n"
        ).encode("utf-8")
        result = analyze_transaction_csv(csv_data, "transactions.csv")
        self.assertEqual(result.total_transactions, 3)
        self.assertEqual(result.transaction_amount, 450.0)
        self.assertEqual(result.velocity, 3)
        self.assertTrue(result.amount_column_found)
        self.assertTrue(result.date_column_found)
        self.assertEqual(result.date_range_days, 24)

    def test_transaction_velocity_30_days(self) -> None:
        # Most recent date: 2023-10-31
        # 30-day cutoff: 2023-10-01
        csv_data = (
            "transaction_date,transaction_amount\n"
            "2023-08-01,500.00\n"   # >30 days before most recent
            "2023-09-15,300.00\n"   # >30 days before most recent
            "2023-10-05,200.00\n"   # within 30 days
            "2023-10-20,150.00\n"   # within 30 days
            "2023-10-31,800.00\n"   # within 30 days (most recent)
        ).encode("utf-8")
        result = analyze_transaction_csv(csv_data, "bank_stmt.csv")
        self.assertEqual(result.total_transactions, 5)
        self.assertEqual(result.velocity, 3)
        self.assertEqual(result.transaction_amount, 800.0)
        self.assertEqual(result.date_range_days, 91)

    def test_transaction_no_date_column(self) -> None:
        csv_data = (
            "id,amount,item\n"
            "1,150.00,Widget\n"
            "2,250.00,Gadget\n"
        ).encode("utf-8")
        result = analyze_transaction_csv(csv_data, "orders.csv")
        self.assertIsNone(result.velocity)
        self.assertIsNone(result.date_range_days)
        self.assertFalse(result.date_column_found)
        self.assertTrue(result.amount_column_found)
        self.assertEqual(result.transaction_amount, 250.0)

    def test_transaction_no_amount_column(self) -> None:
        csv_data = (
            "date,user,action\n"
            "2023-10-01,alice,login\n"
            "2023-10-02,bob,logout\n"
        ).encode("utf-8")
        result = analyze_transaction_csv(csv_data, "activity.csv")
        self.assertIsNone(result.transaction_amount)
        self.assertFalse(result.amount_column_found)
        self.assertTrue(result.date_column_found)
        self.assertEqual(result.velocity, 2)

    def test_transaction_amount_parsing(self) -> None:
        self.assertEqual(_parse_amount("$1,234.56"), 1234.56)
        self.assertEqual(_parse_amount("-500"), 500.0)
        self.assertEqual(_parse_amount("€2,500.00"), 2500.0)
        self.assertEqual(_parse_amount("(300.00)"), 300.0)
        self.assertEqual(_parse_amount("£50.25"), 50.25)
        self.assertEqual(_parse_amount("-$1,234.56"), 1234.56)
        self.assertEqual(_parse_amount("500.00-"), 500.0)
        self.assertIsNone(_parse_amount("invalid"))
        self.assertIsNone(_parse_amount(""))
        self.assertIsNone(_parse_amount(None))

    def test_transaction_date_formats(self) -> None:
        expected = date(2023, 5, 15)
        self.assertEqual(_parse_date("2023-05-15"), expected)
        self.assertEqual(_parse_date("15/05/2023"), expected)
        self.assertEqual(_parse_date("05/15/2023"), expected)
        self.assertEqual(_parse_date("15-05-2023"), expected)
        self.assertEqual(_parse_date("2023/05/15"), expected)
        self.assertEqual(_parse_date("15 May 2023"), expected)
        self.assertEqual(_parse_date("15-May-2023"), expected)
        self.assertEqual(_parse_date("2023-05-15T10:30:00Z"), expected)
        self.assertIsNone(_parse_date("not-a-date"))
        self.assertIsNone(_parse_date(""))
        self.assertIsNone(_parse_date(None))

    def test_transaction_exceeding_size_limit_raises(self) -> None:
        oversized = b" " * (_MAX_TRANSACTION_BYTES + 1024)
        with self.assertRaises(ValueError):
            analyze_transaction_csv(oversized, "oversized.csv")

    def test_transaction_malformed_rows(self) -> None:
        csv_data = (
            "date,amount\n"
            "2023-10-01,100.00\n"
            "corrupt-date,bad-amount\n"
            "2023-10-15,300.00\n"
            "2023-10-20\n"
        ).encode("utf-8")
        result = analyze_transaction_csv(csv_data, "dirty.csv")
        self.assertEqual(result.total_transactions, 4)
        self.assertEqual(result.transaction_amount, 300.0)
        self.assertEqual(result.velocity, 3)
        self.assertTrue(len(result.parse_warnings) >= 2)


if __name__ == "__main__":
    unittest.main()
