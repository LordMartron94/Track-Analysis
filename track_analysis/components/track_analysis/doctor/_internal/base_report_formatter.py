from abc import ABC, abstractmethod
from typing import List
import math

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

    # noinspection t
    def _get_timing_comparison_line(self, time_a: float, time_b: float) -> str:
        """
        Generates a readable string comparing two time values.

        Now also reports:
          - Speedup factor (×): how many times faster the faster algorithm is.
          - Orders of magnitude: log10(speedup factor).

        Notes:
            - Handles zero/near-zero times safely.
            - Uses the slower/faster ratio so factor >= 1.
        """
        # Equal (within numerical noise)
        if abs(time_a - time_b) < 1e-9:
            return "Both algorithms performed equally."

        # Identify faster/slower
        faster_alg, slower_alg = ("A", "B") if time_a < time_b else ("B", "A")
        faster_time, slower_time = (time_a, time_b) if time_a < time_b else (time_b, time_a)
        time_diff = max(0.0, slower_time - faster_time)

        # Edge cases for zeros/tiny values
        tiny = 1e-12
        if slower_time <= tiny and faster_time <= tiny:
            return f"Both algorithms completed essentially instantly (≤{tiny}s)."
        if slower_time <= tiny:
            return f"Algorithm {faster_alg} was faster (other reported ~0s)."
        if faster_time <= tiny:
            # Effectively “infinite” speedup — avoid division by ~0
            percent_diff = 100.0  # faster vs slower ~ 100% improvement
            return (f"Algorithm {faster_alg} was faster by "
                    f"{self._time_utils.format_time(time_diff, TimeFormat.HMSMilMic, round_digits=6)} "
                    f"({percent_diff:.2f}%). (Speedup ≫ 1e12×; orders of magnitude ≫ 12)")

        # Normal case
        percent_diff = (time_diff / slower_time) * 100.0
        factor = slower_time / faster_time  # >= 1
        orders = math.log10(factor) if factor > 0 else float("inf")

        return (
            f"Algorithm {faster_alg} was faster by "
            f"{self._time_utils.format_time(time_diff, TimeFormat.HMSMilMic, round_digits=6)} "
            f"({percent_diff:.2f}%). "
            f"(~{factor:.2f}× faster; ~{orders:.2f} orders of magnitude)."
        )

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
