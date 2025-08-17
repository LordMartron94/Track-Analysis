from typing import List, Optional

from track_analysis.components.md_common_python.py_common.time_handling import TimeFormat
from track_analysis.components.track_analysis.doctor._internal.base_report_formatter import BaseReportFormatter
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.report_stats import ReportStats

def _fmt_bytes(b: Optional[int]) -> str:
    if not isinstance(b, int) or b < 0:
        return "n/a"
    units = ["B", "KB", "MB", "GB", "TB"]
    v = float(b)
    u = 0
    while v >= 1024.0 and u < len(units) - 1:
        v /= 1024.0
        u += 1
    return f"{v:.1f} {units[u]}"

def _fmt_pct(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100.0:.2f}%"

class PerformanceReportFormatter(BaseReportFormatter):
    def _get_report_title(self) -> str:
        return "Algorithm Performance (Time & Memory) Report"

    def _get_details_title(self) -> str:
        return "Detailed Step Time & Memory"

    # noinspection t
    def _format_summary(self, stats: ReportStats) -> str:
        ta = stats.total_time_a
        tb = stats.total_time_b

        if not stats.has_reference:
            lines = [
                f"Total Time: {self._time_utils.format_time(ta, TimeFormat.HMSMilMic, round_digits=6)}",
                f"Total RSS Δ: {_fmt_bytes(stats.total_rss_delta_a_bytes)}",
                f"Total Py Peak: {_fmt_bytes(stats.total_py_peak_a_bytes)}",
                f"Total GPU Peak: {_fmt_bytes(stats.total_gpu_peak_a_bytes)}",
            ]
            return "\n".join(lines)

        faster = "A" if (tb is not None and ta < tb) else ("B" if (tb is not None and tb < ta) else "A=B")
        if tb and ta and ta != tb:
            speedup = (tb / ta) if ta < tb else (ta / tb)
            speedup_line = f"Overall Speedup: ~{speedup:.2f}× ({faster} faster)"
        else:
            speedup_line = "Overall Speedup: n/a"

        lines = [
            f"Total Time (A): {self._time_utils.format_time(ta, TimeFormat.HMSMilMic, round_digits=6)}",
            f"Total Time (B): {self._time_utils.format_time(tb or 0.0, TimeFormat.HMSMilMic, round_digits=6)}",
            self._get_timing_comparison_line(ta, tb),
            speedup_line,
            "",
            f"Total RSS Δ (A): {_fmt_bytes(stats.total_rss_delta_a_bytes)}",
            f"Total RSS Δ (B): {_fmt_bytes(stats.total_rss_delta_b_bytes)}",
            f"Total Py Peak (A): {_fmt_bytes(stats.total_py_peak_a_bytes)}",
            f"Total Py Peak (B): {_fmt_bytes(stats.total_py_peak_b_bytes)}",
            f"Total GPU Peak (A): {_fmt_bytes(stats.total_gpu_peak_a_bytes)}",
            f"Total GPU Peak (B): {_fmt_bytes(stats.total_gpu_peak_b_bytes)}",
        ]
        return "\n".join(lines)

    # noinspection t
    def _format_details(self, step_reports: List[AlgorithmStepReport]) -> str:
        total_time_a = sum(r.algorithm_a_time_taken_seconds for r in step_reports) or 0.0
        total_time_b = sum((r.algorithm_b_time_taken_seconds or 0.0) for r in step_reports) or 0.0
        has_b = any(r.algorithm_b_time_taken_seconds is not None for r in step_reports)

        total_rss_a = sum((r.algorithm_a_memory.process_rss_delta_bytes or 0)
                          for r in step_reports if r.algorithm_a_memory is not None) or 0
        total_rss_b = sum(((r.algorithm_b_memory.process_rss_delta_bytes or 0)
                           for r in step_reports if r.algorithm_b_memory is not None), start=0) if has_b else 0

        out: List[str] = []

        for i, r in enumerate(step_reports):
            a_t = r.algorithm_a_time_taken_seconds
            b_t = r.algorithm_b_time_taken_seconds

            a_share_t = (a_t / total_time_a) if total_time_a > 0 else None
            b_share_t = ((b_t or 0.0) / total_time_b) if (has_b and total_time_b > 0 and b_t is not None) else None

            a_mem = r.algorithm_a_memory
            b_mem = r.algorithm_b_memory

            a_rss = a_mem.process_rss_delta_bytes if a_mem else None
            b_rss = b_mem.process_rss_delta_bytes if b_mem else None

            a_share_rss = (float(a_rss) / float(total_rss_a)) if (isinstance(a_rss, int) and total_rss_a > 0) else None
            b_share_rss = (float(b_rss) / float(total_rss_b)) if (has_b and isinstance(b_rss, int) and total_rss_b > 0) else None

            out.extend([
                f"\n--- Step {i+1}: {r.step_name} ---",
                "Timing:",
                f"  - A: {self._time_utils.format_time(a_t, TimeFormat.HMSMilMic, round_digits=6)}  | Share of total: {_fmt_pct(a_share_t)}",
            ])

            if has_b:
                out.extend([
                    f"  - B: {self._time_utils.format_time(b_t or 0.0, TimeFormat.HMSMilMic, round_digits=6)}  | Share of total: {_fmt_pct(b_share_t)}",
                    f"  - Compare: {self._get_timing_comparison_line(a_t, b_t)}",
                ])
            else:
                out.append("  - Compare: Single-algorithm mode; no comparison.")

            out.append("Memory (per step):")
            out.append(
                f"  - A: RSSΔ={_fmt_bytes(a_rss)}, PyPeak={_fmt_bytes(a_mem.py_peak_bytes) if a_mem else 'n/a'}, "
                f"Allocs={a_mem.py_alloc_count if a_mem else 'n/a'}, GPUpeak={_fmt_bytes(a_mem.gpu_peak_bytes) if (a_mem and a_mem.gpu_peak_bytes is not None) else 'n/a'} "
                f"| Share of total RSSΔ: {_fmt_pct(a_share_rss)}"
            )

            if has_b:
                out.append(
                    f"  - B: RSSΔ={_fmt_bytes(b_rss)}, PyPeak={_fmt_bytes(b_mem.py_peak_bytes) if b_mem else 'n/a'}, "
                    f"Allocs={b_mem.py_alloc_count if b_mem else 'n/a'}, GPUpeak={_fmt_bytes(b_mem.gpu_peak_bytes) if (b_mem and b_mem.gpu_peak_bytes is not None) else 'n/a'} "
                    f"| Share of total RSSΔ: {_fmt_pct(b_share_rss)}"
                )

            if getattr(r, "algorithm_a_memory", None):
                nrt = r.algorithm_a_memory
                out.extend([
                    "NRT (Numba runtime):",
                    f"  - A: allocΔ={getattr(nrt, 'nrt_allocs_delta', None)} | freeΔ={getattr(nrt, 'nrt_frees_delta', None)} | "
                    f"mi_allocΔ={getattr(nrt, 'nrt_mi_allocs_delta', None)} | mi_freeΔ={getattr(nrt, 'nrt_mi_frees_delta', None)}",
                ])

        return "\n".join(out).lstrip()
