from typing import List

from track_analysis.components.track_analysis.doctor._internal.base_report_formatter import BaseReportFormatter
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.report_stats import ReportStats


class AccuracyReportFormatter(BaseReportFormatter):
    """Formats a report focusing only on algorithm accuracy."""

    def _get_report_title(self) -> str:
        return "Algorithm Accuracy Report"

    def _get_details_title(self) -> str:
        return "Detailed Step Accuracy"

    def _format_summary(self, stats: ReportStats) -> str:
        """Formats a summary of the overall accuracy results."""
        overall_status = "✅ ALL PASSED" if stats.failed_count == 0 else f"❌ {stats.failed_count} FAILED"
        summary_lines = [
            f"Overall Status: {overall_status}",
            f"Total Steps: {stats.total_steps} | Passed: {stats.passed_count} | Failed: {stats.failed_count}",
        ]
        return "\n".join(summary_lines)

    def _format_details(self, step_reports: List[AlgorithmStepReport]) -> str:
        """Formats the accuracy result for each individual step."""
        detail_lines = []
        for i, report in enumerate(step_reports):
            status_icon = "✅" if report.accuracy_passed else "❌"
            status_text = "PASS" if report.accuracy_passed else "FAIL"

            detail_lines.extend([
                f"\n--- Step {i+1}: {report.step_name} ---",
                f"  Status: {status_icon} {status_text}",
            ])
            if not report.accuracy_passed:
                detail_lines.append(f"    Reason: {report.accuracy_failure_reason}")

        return "\n".join(detail_lines).lstrip()
