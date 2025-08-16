from typing import List

from track_analysis.components.md_common_python.py_common.time_handling import TimeFormat
from track_analysis.components.track_analysis.doctor._internal.accuracy_report_formatter import AccuracyReportFormatter
from track_analysis.components.track_analysis.doctor._internal.base_report_formatter import BaseReportFormatter
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.report_stats import ReportStats
from track_analysis.components.track_analysis.doctor._internal.time_report_formatter import TimeReportFormatter


class ComprehensiveReportFormatter(BaseReportFormatter):
    """Formats a report with both accuracy and performance details."""

    def _get_report_title(self) -> str:
        return "Comprehensive Algorithm Health Report"

    def _get_details_title(self) -> str:
        return "Detailed Step Analysis"

    def _format_summary(self, stats: ReportStats) -> str:
        """Formats a summary of both accuracy and timing."""
        accuracy_formatter = AccuracyReportFormatter()
        time_formatter = TimeReportFormatter()

        # Reuse the summary logic from the specific formatters
        accuracy_summary = accuracy_formatter._format_summary(stats)
        timing_summary = time_formatter._format_summary(stats)

        return f"{accuracy_summary}\n\n--- Timing Summary ---\n{timing_summary}"

    def _format_details(self, step_reports: List[AlgorithmStepReport]) -> str:
        """Formats both accuracy and timing details for each step."""
        detail_lines = []
        for i, report in enumerate(step_reports):
            status_icon = "✅" if report.accuracy_passed else "❌"
            status_text = "PASS" if report.accuracy_passed else "FAIL"
            timing_comparison = self._get_timing_comparison_line(
                report.algorithm_a_time_taken_seconds,
                report.algorithm_b_time_taken_seconds,
            )

            detail_lines.extend([
                f"\n--- Step {i+1}: {report.step_name} ---",
                f"  Accuracy: {status_icon} {status_text}",
            ])
            if not report.accuracy_passed:
                detail_lines.append(f"    Reason: {report.accuracy_failure_reason}")

            detail_lines.extend([
                "  Timing:",
                f"    - Algorithm A: {self._time_utils.format_time(report.algorithm_a_time_taken_seconds, TimeFormat.HMSMilMic, round_digits=6)}",
                f"    - Algorithm B: {self._time_utils.format_time(report.algorithm_b_time_taken_seconds, TimeFormat.HMSMilMic, round_digits=6)}",
                f"    - Comparison: {timing_comparison}",
            ])

        return "\n".join(detail_lines).lstrip()
