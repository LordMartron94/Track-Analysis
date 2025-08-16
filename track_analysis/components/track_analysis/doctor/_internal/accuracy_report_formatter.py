from typing import List

from track_analysis.components.track_analysis.doctor._internal.base_report_formatter import BaseReportFormatter
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.report_stats import ReportStats

class AccuracyReportFormatter(BaseReportFormatter):
    """Formats a report focusing only on algorithm accuracy (if reference exists)."""

    def _get_report_title(self) -> str:
        return "Algorithm Accuracy Report"

    def _get_details_title(self) -> str:
        return "Detailed Step Accuracy"

    def _format_summary(self, stats: ReportStats) -> str:
        if not stats.has_reference:
            return "Overall Status: n/a (no reference provided)\nTotal Steps: {0}".format(stats.total_steps)

        overall_status = "✅ ALL PASSED" if stats.failed_count == 0 else f"❌ {stats.failed_count} FAILED"
        summary_lines = [
            f"Overall Status: {overall_status}",
            f"Total Steps: {stats.total_steps} | Passed: {stats.passed_count} | Failed: {stats.failed_count}",
        ]
        return "\n".join(summary_lines)

    # noinspection t
    def _format_details(self, step_reports: List[AlgorithmStepReport]) -> str:
        if not any(r.accuracy_passed is not None for r in step_reports):
            return "Accuracy checks skipped (no reference provided)."

        detail_lines = []
        for i, report in enumerate(step_reports):
            if report.accuracy_passed is None:
                detail_lines.extend([
                    f"\n--- Step {i+1}: {report.step_name} ---",
                    f"  Status: n/a (no reference or accuracy function)",
                ])
                continue

            status_icon = "✅" if report.accuracy_passed else "❌"
            status_text = "PASS" if report.accuracy_passed else "FAIL"

            detail_lines.extend([
                f"\n--- Step {i+1}: {report.step_name} ---",
                f"  Status: {status_icon} {status_text}",
            ])
            if report.accuracy_passed is False and report.accuracy_failure_reason:
                detail_lines.append(f"    Reason: {report.accuracy_failure_reason}")

        return "\n".join(detail_lines).lstrip()
