from abc import ABC, abstractmethod
from typing import List

from track_analysis.components.md_common_python.py_common.time_handling import TimeUtils, TimeFormat
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.report_stats import ReportStats


class BaseReportFormatter(ABC):
    """
    An abstract base class for creating algorithm reports.

    It provides a template for report generation, handling common logic
    like statistics calculation and leaving specific content formatting
    to its subclasses.
    """
    def __init__(self):
        self._time_utils = TimeUtils()

    def format_report(self, step_reports: List[AlgorithmStepReport]) -> str:
        """Generates a structured report string."""
        if not step_reports:
            return "No algorithm steps were provided to generate a report."

        stats = self._calculate_summary_stats(step_reports)
        summary_section = self._format_summary(stats)
        details_section = self._format_details(step_reports)

        report_parts = [
            f"======= {self._get_report_title()} =======",
            summary_section,
            f"\n======= {self._get_details_title()} =======",
            details_section,
            "\n================ End of Report ================",
        ]
        return "\n".join(report_parts)

    def _calculate_summary_stats(self, step_reports: List[AlgorithmStepReport]) -> ReportStats:
        """Calculates aggregate statistics from all step reports."""
        passed_count = sum(1 for r in step_reports if r.accuracy_passed)
        return ReportStats(
            passed_count=passed_count,
            failed_count=len(step_reports) - passed_count,
            total_steps=len(step_reports),
            total_time_a=sum(r.algorithm_a_time_taken_seconds for r in step_reports),
            total_time_b=sum(r.algorithm_b_time_taken_seconds for r in step_reports),
        )

    def _get_timing_comparison_line(self, time_a: float, time_b: float) -> str:
        """Generates a readable string comparing two time values."""
        if abs(time_a - time_b) < 1e-9:
            return "Both algorithms performed equally."

        faster_alg, slower_alg = ("A", "B") if time_a < time_b else ("B", "A")
        faster_time, slower_time = min(time_a, time_b), max(time_a, time_b)
        time_diff = slower_time - faster_time

        if slower_time == 0:
            return f"Algorithm {faster_alg} was faster (other was 0s)."

        percent_diff = (time_diff / slower_time) * 100
        return f"Algorithm {faster_alg} was faster by {self._time_utils.format_time(time_diff, TimeFormat.HMSMilMic, round_digits=6)} ({percent_diff:.2f}%)."

    @abstractmethod
    def _get_report_title(self) -> str:
        """Returns the main title for the report."""
        pass

    @abstractmethod
    def _get_details_title(self) -> str:
        """Returns the title for the details section."""
        pass

    @abstractmethod
    def _format_summary(self, stats: ReportStats) -> str:
        """Formats the summary section of the report."""
        pass

    @abstractmethod
    def _format_details(self, step_reports: List[AlgorithmStepReport]) -> str:
        """Formats the step-by-step detail section of the report."""
        pass
