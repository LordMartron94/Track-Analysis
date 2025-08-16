from abc import ABC, abstractmethod
from typing import List, Optional
import math

from track_analysis.components.md_common_python.py_common.time_handling import TimeUtils, TimeFormat
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.report_stats import ReportStats

class BaseReportFormatter(ABC):
    """
    Template for report generation. Subclasses define titles and body sections.
    Handles both compare-mode and single-mode.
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
        has_reference = any(r.algorithm_b_time_taken_seconds is not None for r in step_reports)

        passed_count = sum(1 for r in step_reports if (r.accuracy_passed is True))
        failed_count = sum(1 for r in step_reports if (r.accuracy_passed is False))

        def _sum_int(getter):
            total = 0
            for r in step_reports:
                v = getter(r)
                if isinstance(v, int) and v >= 0:
                    total += v
            return total

        total_time_a = sum(r.algorithm_a_time_taken_seconds for r in step_reports)
        total_time_b = sum((r.algorithm_b_time_taken_seconds or 0.0) for r in step_reports) if has_reference else None

        total_rss_delta_a = _sum_int(lambda r: (r.algorithm_a_memory.process_rss_delta_bytes
                                                if r.algorithm_a_memory else 0))
        total_rss_delta_b = (_sum_int(lambda r: (r.algorithm_b_memory.process_rss_delta_bytes
                                                 if r.algorithm_b_memory else 0))
                             if has_reference else None)

        total_py_peak_a   = _sum_int(lambda r: (r.algorithm_a_memory.py_peak_bytes
                                                if r.algorithm_a_memory else 0))
        total_py_peak_b   = (_sum_int(lambda r: (r.algorithm_b_memory.py_peak_bytes
                                                 if r.algorithm_b_memory else 0))
                             if has_reference else None)

        total_gpu_peak_a  = _sum_int(lambda r: (r.algorithm_a_memory.gpu_peak_bytes
                                                if (r.algorithm_a_memory and r.algorithm_a_memory.gpu_peak_bytes is not None) else 0))
        total_gpu_peak_b  = (_sum_int(lambda r: (r.algorithm_b_memory.gpu_peak_bytes
                                                 if (r.algorithm_b_memory and r.algorithm_b_memory.gpu_peak_bytes is not None) else 0))
                             if has_reference else None)

        return ReportStats(
            passed_count=passed_count,
            failed_count=failed_count,
            total_steps=len(step_reports),
            total_time_a=total_time_a,
            total_time_b=total_time_b,
            total_rss_delta_a_bytes=total_rss_delta_a,
            total_rss_delta_b_bytes=total_rss_delta_b,
            total_py_peak_a_bytes=total_py_peak_a,
            total_py_peak_b_bytes=total_py_peak_b,
            total_gpu_peak_a_bytes=total_gpu_peak_a,
            total_gpu_peak_b_bytes=total_gpu_peak_b,
            has_reference=has_reference,
        )

    # noinspection t
    def _get_timing_comparison_line(self, time_a: float, time_b: Optional[float]) -> str:
        if time_b is None:
            return "Single-algorithm mode; no comparison."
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
    def _get_report_title(self) -> str: ...
    @abstractmethod
    def _get_details_title(self) -> str: ...
    @abstractmethod
    def _format_summary(self, stats: ReportStats) -> str: ...
    @abstractmethod
    def _format_details(self, step_reports: List[AlgorithmStepReport]) -> str: ...
