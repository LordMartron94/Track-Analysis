from typing import List

from track_analysis.components.md_common_python.py_common.time_handling import TimeFormat
from track_analysis.components.track_analysis.doctor._internal.base_report_formatter import BaseReportFormatter
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.report_stats import ReportStats


class TimeReportFormatter(BaseReportFormatter):
    """Formats a report focusing only on algorithm performance (timing)."""

    def _get_report_title(self) -> str:
        return "Algorithm Performance Report"

    def _get_details_title(self) -> str:
        return "Detailed Step Timings"

    def _format_summary(self, stats: ReportStats) -> str:
        """Formats a summary of the total execution times."""
        summary_lines = [
            f"Total Time (Algorithm A): {self._time_utils.format_time(stats.total_time_a, TimeFormat.HMSMilMic, round_digits=6)}",
            f"Total Time (Algorithm B): {self._time_utils.format_time(stats.total_time_b, TimeFormat.HMSMilMic, round_digits=6)}",
            self._get_timing_comparison_line(stats.total_time_a, stats.total_time_b),
        ]
        return "\n".join(summary_lines)

    def _format_details(self, step_reports: List[AlgorithmStepReport]) -> str:
        """Formats the timing details for each individual step."""
        detail_lines = []
        for i, report in enumerate(step_reports):
            timing_comparison = self._get_timing_comparison_line(
                report.algorithm_a_time_taken_seconds,
                report.algorithm_b_time_taken_seconds,
            )
            detail_lines.extend([
                f"\n--- Step {i+1}: {report.step_name} ---",
                f"  - Algorithm A: {self._time_utils.format_time(report.algorithm_a_time_taken_seconds, TimeFormat.HMSMilMic, round_digits=6)}",
                f"  - Algorithm B: {self._time_utils.format_time(report.algorithm_b_time_taken_seconds, TimeFormat.HMSMilMic, round_digits=6)}",
                f"  - Comparison: {timing_comparison}",
            ])
        return "\n".join(detail_lines).lstrip()
