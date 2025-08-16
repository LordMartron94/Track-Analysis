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
        if not step_reports:
            return "No algorithm steps were provided to generate a report."

        stats = self._calculate_summary_stats(step_reports)
        summary_section = self._format_summary(stats)
        details_section = self._format_details(step_reports)
        
        return "\n".join([
            f"======= {self._get_report_title()} =======",
            summary_section,
            f"\n======= {self._get_details_title()} =======",
            details_section,
            "\n================ End of Report ================",
        ])

    # noinspection t
    def _calculate_summary_stats(self, step_reports: List[AlgorithmStepReport]) -> ReportStats:
        passed_count = sum(1 for r in step_reports if r.accuracy_passed)
        def _sum_or_zero(getter):
            total = 0
            for r in step_reports:
                v = getter(r)
                total += int(v) if isinstance(v, int) and v >= 0 else 0
            return total

        total_rss_delta_a = _sum_or_zero(lambda r: (r.algorithm_a_memory.process_rss_delta_bytes
                                                    if r.algorithm_a_memory else 0))
        total_rss_delta_b = _sum_or_zero(lambda r: (r.algorithm_b_memory.process_rss_delta_bytes
                                                    if r.algorithm_b_memory else 0))
        total_py_peak_a   = _sum_or_zero(lambda r: (r.algorithm_a_memory.py_peak_bytes
                                                    if r.algorithm_a_memory else 0))
        total_py_peak_b   = _sum_or_zero(lambda r: (r.algorithm_b_memory.py_peak_bytes
                                                    if r.algorithm_b_memory else 0))
        total_gpu_peak_a  = _sum_or_zero(lambda r: (r.algorithm_a_memory.gpu_peak_bytes
                                                    if (r.algorithm_a_memory and r.algorithm_a_memory.gpu_peak_bytes is not None) else 0))
        total_gpu_peak_b  = _sum_or_zero(lambda r: (r.algorithm_b_memory.gpu_peak_bytes
                                                    if (r.algorithm_b_memory and r.algorithm_b_memory.gpu_peak_bytes is not None) else 0))

        return ReportStats(
            passed_count=passed_count,
            failed_count=len(step_reports) - passed_count,
            total_steps=len(step_reports),
            total_time_a=sum(r.algorithm_a_time_taken_seconds for r in step_reports),
            total_time_b=sum(r.algorithm_b_time_taken_seconds for r in step_reports),
            total_rss_delta_a_bytes=total_rss_delta_a,
            total_rss_delta_b_bytes=total_rss_delta_b,
            total_py_peak_a_bytes=total_py_peak_a,
            total_py_peak_b_bytes=total_py_peak_b,
            total_gpu_peak_a_bytes=total_gpu_peak_a,
            total_gpu_peak_b_bytes=total_gpu_peak_b,
        )

    # noinspection t
    def _get_timing_comparison_line(self, time_a: float, time_b: float) -> str:
        if abs(time_a - time_b) < 1e-9:
            return "Both algorithms performed equally."
        faster_alg, slower_alg = ("A", "B") if time_a < time_b else ("B", "A")
        faster_time, slower_time = (time_a, time_b) if time_a < time_b else (time_b, time_a)

        time_diff = max(0.0, slower_time - faster_time)
        tiny = 1e-12

        if slower_time <= tiny and faster_time <= tiny:
            return f"Both algorithms completed essentially instantly (≤{tiny}s)."
        if slower_time <= tiny:
            return f"Algorithm {faster_alg} was faster (other reported ~0s)."
        if faster_time <= tiny:
            percent_diff = 100.0
            return (f"Algorithm {faster_alg} was faster by "
                    f"{self._time_utils.format_time(time_diff, TimeFormat.HMSMilMic, round_digits=6)} "
                    f"({percent_diff:.2f}%). (Speedup ≫ 1e12×; orders of magnitude ≫ 12)")

        percent_diff = (time_diff / slower_time) * 100.0
        factor = slower_time / faster_time
        orders = math.log10(factor) if factor > 0 else float("inf")

        return (f"Algorithm {faster_alg} was faster by "
                f"{self._time_utils.format_time(time_diff, TimeFormat.HMSMilMic, round_digits=6)} "
                f"({percent_diff:.2f}%). "
                f"(~{factor:.2f}× faster; ~{orders:.2f} orders of magnitude).")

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
