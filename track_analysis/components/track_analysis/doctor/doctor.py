import gc
import time
import tracemalloc
from typing import Protocol, runtime_checkable, Callable, List, Tuple, TypeVar, Optional

import psutil

from track_analysis.components.md_common_python.py_common.type_checking.protocol_enforcing import \
    protocol_signatures_check_minimally_valid
from track_analysis.components.track_analysis.doctor._internal.accuracy_report_formatter import AccuracyReportFormatter
from track_analysis.components.track_analysis.doctor._internal.comprehensive_report_formatter import \
    ComprehensiveReportFormatter
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_map_entry import \
    AlgorithmStepMapEntry
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.memory_stats import MemoryStats
from track_analysis.components.track_analysis.doctor._internal.performance_formatter import PerformanceReportFormatter

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

T = TypeVar("T")

@runtime_checkable
class LoggerProtocol(Protocol):
    def trace(self, message: str, separator: str):
        ...

    def info(self, message: str, separator: str):
        ...

    def warning(self, message: str, separator: str):
        ...


class Doctor:
    """
    An API to diagnose and compare algorithms.
    """
    def __init__(self, logger: LoggerProtocol, *, capture_memory: bool = True):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        if not isinstance(self._logger, LoggerProtocol):
            raise TypeError("Logger must adhere to LoggerProtocol (missing attributes).")

        sig_errors = protocol_signatures_check_minimally_valid(self._logger, LoggerProtocol)
        if sig_errors:
            raise TypeError("Logger has incompatible signatures:\n  - " + "\n  - ".join(sig_errors))

        self._algorithm_steps: List[AlgorithmStepMapEntry] = []

        self._comprehensive_report_formatter: ComprehensiveReportFormatter = ComprehensiveReportFormatter()
        self._accuracy_report_formatter: AccuracyReportFormatter = AccuracyReportFormatter()
        self._performance_report_formatter: PerformanceReportFormatter = PerformanceReportFormatter()

        self._capture_memory = bool(capture_memory)
        self._logger.trace("Successfully initialized.", separator=self._separator)

    #region PREPARATION

    @staticmethod
    def preparation_algorithm_step_create(
            step_name: str,
            to_diagnose_funcs: List[Callable[[], T]],
            reference_funcs: List[Callable[[], T]],
            accuracy_func: Callable[[T, T], Tuple[bool, str]]
    ) -> AlgorithmStepMapEntry:
        """
        Creates a step map entry between two algorithms.

        Args:
            step_name: The name of the step to create.
            to_diagnose_funcs: A list of functions corresponding to this step within the algorithm to be diagnosed.
            reference_funcs: A list of functions corresponding to this step within the reference algorithm.
            accuracy_func: A function that validates the accuracy of the output of this step. It takes as argument the output of the two steps (diagnose, reference) and outputs a bool representing if the check passed and a string representing a failure reason.

        Returns:
            An algorithm step map entry.
        """

        return AlgorithmStepMapEntry(
            step_name=step_name,
            algorithm_a_funcs=to_diagnose_funcs,
            algorithm_b_funcs=reference_funcs,
            accuracy_func=accuracy_func,
        )

    @staticmethod
    def preparation_single_algorithm_step_create(
            step_name: str,
            funcs: List[Callable[[], T]],
    ) -> AlgorithmStepMapEntry:
        """
        Convenience creator for single-algorithm profiling steps.
        """
        return AlgorithmStepMapEntry(
            step_name=step_name,
            algorithm_a_funcs=funcs,
            algorithm_b_funcs=None,
            accuracy_func=None,
        )

    def preparation_algorithm_steps_add(self, steps: List[AlgorithmStepMapEntry]) -> None:
        """
        Adds previously created algorithm steps to the list of steps.

        Args:
            steps: The list of algorithms to add.
        """
        self._algorithm_steps.extend(steps)

    def preparation_algorithm_steps_clear(self):
        """
        Removes previously created algorithm steps from the list of steps.
        """
        self._algorithm_steps.clear()

    #endregion PREPARATION

    #region DIAGNOSIS

    def diagnosis_comprehensive_report_log(self) -> None:
        """
        Runs the full diagnosis and logs a comprehensive report.

        This report includes a summary and detailed breakdown of both the
        accuracy and performance (timing) for each step of the algorithms.
        """
        step_reports = self._diagnosis_reports_run_and_collect()
        report = self._comprehensive_report_formatter.format_report(step_reports)
        self._logger.info(f"Comprehensive report:\n{report}", separator=self._separator)

    def diagnosis_accuracy_only_report_log(self) -> None:
        """
        Runs the full diagnosis and logs an accuracy-focused report.

        This report focuses on the correctness of the diagnosis algorithm,
        detailing pass/fail status and failure reasons for each step.
        Timing data is collected but not included in the final log output.
        """
        step_reports = self._diagnosis_reports_run_and_collect()
        report = self._accuracy_report_formatter.format_report(step_reports)
        self._logger.info(f"Accuracy-only report:\n{report}", separator=self._separator)

    def diagnosis_performance_only_report_log(self) -> None:
        """
        Runs the full diagnosis and logs a performance-focused report.

        This report focuses on the performance of the diagnosis algorithm,
        detailing system resources usage in addition to generic timing.
        """

        step_reports = self._diagnosis_reports_run_and_collect()
        report = self._performance_report_formatter.format_report(step_reports)
        self._logger.info(f"Performance report:\n{report}", separator=self._separator)

    #endregion DIAGNOSIS

    # region INTERNAL

    def _diagnosis_reports_run_and_collect(self) -> List[AlgorithmStepReport]:
        step_reports: List[AlgorithmStepReport] = []
        for algorithm_step in self._algorithm_steps:
            a_out, a_time, a_mem = self._run_with_metrics(algorithm_step.algorithm_a_funcs)

            b_time: Optional[float] = None
            b_mem: Optional[MemoryStats] = None
            passed: Optional[bool] = None
            reason: Optional[str] = None

            if algorithm_step.algorithm_b_funcs:
                b_out, b_time, b_mem = self._run_with_metrics(algorithm_step.algorithm_b_funcs)
                if algorithm_step.accuracy_func:
                    passed, reason = algorithm_step.accuracy_func(a_out, b_out)
                else:
                    passed, reason = None, "No accuracy function provided."

            step_reports.append(
                AlgorithmStepReport(
                    step_name=algorithm_step.step_name,
                    accuracy_passed=passed,
                    accuracy_failure_reason=reason,
                    algorithm_a_time_taken_seconds=a_time,
                    algorithm_b_time_taken_seconds=b_time,
                    algorithm_a_memory=a_mem,
                    algorithm_b_memory=b_mem,
                )
            )
        return step_reports

    # noinspection t
    def _run_with_metrics(self, funcs: List[Callable[[], T]]) -> tuple[Optional[T], float, Optional[MemoryStats]]:
        proc = psutil.Process()
        gpu_peak = None

        gc.collect()
        rss_before = proc.memory_info().rss
        if self._capture_memory:
            tracemalloc.clear_traces()
            tracemalloc.start()
            snap_before = tracemalloc.take_snapshot()
            if _HAS_TORCH and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        out: Optional[T] = None
        for f in funcs:
            out = f()
        elapsed = time.perf_counter() - start

        py_cur = py_peak = alloc_count = 0
        if self._capture_memory:
            snap_after = tracemalloc.take_snapshot()
            stats = snap_after.compare_to(snap_before, "lineno")
            alloc_count = int(sum(max(0, s.count_diff) for s in stats))
            py_cur, py_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            if _HAS_TORCH and torch.cuda.is_available():
                torch.cuda.synchronize()
                gpu_peak = int(torch.cuda.max_memory_allocated())

        rss_after = proc.memory_info().rss
        rss_delta = max(0, int(rss_after - rss_before))

        mem = MemoryStats(
            process_rss_before_bytes=int(rss_before),
            process_rss_after_bytes=int(rss_after),
            process_rss_delta_bytes=rss_delta,
            py_current_bytes=int(py_cur),
            py_peak_bytes=int(py_peak),
            py_alloc_count=int(alloc_count),
            gpu_peak_bytes=(int(gpu_peak) if gpu_peak is not None else None),
        ) if self._capture_memory else None

        return out, elapsed, mem

    # endregion INTERNAL

