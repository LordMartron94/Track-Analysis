from typing import List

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
            f"Total Time (Algorithm A): {stats.total_time_a:.4f}s",
            f"Total Time (Algorithm B): {stats.total_time_b:.4f}s",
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
                f"  - Algorithm A: {report.algorithm_a_time_taken_seconds:.4f}s",
                f"  - Algorithm B: {report.algorithm_b_time_taken_seconds:.4f}s",
                f"  - Comparison: {timing_comparison}",
            ])
        return "\n".join(detail_lines).lstrip()
