"""Safe, non-executing inspection of user-supplied software project evidence."""

from credilens_ai.project_scanner.scanner import ScanError, scan_uploads

__all__ = ["ScanError", "scan_uploads"]
