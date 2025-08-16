import time
from typing import Protocol, runtime_checkable, Callable, List, Tuple, TypeVar

from track_analysis.components.md_common_python.py_common.type_checking.protocol_enforcing import \
    protocol_signatures_check_minimally_valid
from track_analysis.components.track_analysis.doctor._internal.accuracy_report_formatter import AccuracyReportFormatter
from track_analysis.components.track_analysis.doctor._internal.comprehensive_report_formatter import \
    ComprehensiveReportFormatter
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_map_entry import \
    AlgorithmStepMapEntry
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.time_report_formatter import TimeReportFormatter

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
    def __init__(self, logger: LoggerProtocol):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        if not isinstance(self._logger, LoggerProtocol):
            raise TypeError("Logger must adhere to LoggerProtocol (missing attributes).")

        sig_errors = protocol_signatures_check_minimally_valid(self._logger, LoggerProtocol)
        if sig_errors:
            raise TypeError("Logger has incompatible signatures:\n  - " + "\n  - ".join(sig_errors))

        self._algorithm_steps: List[AlgorithmStepMapEntry] = []
        self._comprehensive_report_formatter: ComprehensiveReportFormatter = ComprehensiveReportFormatter()
        self._time_report_formatter: TimeReportFormatter = TimeReportFormatter()
        self._accuracy_report_formatter: AccuracyReportFormatter = AccuracyReportFormatter()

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

        # noinspection PyTypeChecker
        return AlgorithmStepMapEntry(
            step_name=step_name,
            algorithm_a_funcs=to_diagnose_funcs,
            algorithm_b_funcs=reference_funcs,
            accuracy_func=accuracy_func,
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

    def diagnosis_reports_run_and_collect(self) -> List[AlgorithmStepReport]:
        step_reports: List[AlgorithmStepReport] = []

        for algorithm_step in self._algorithm_steps:
            diagnosis_algorithm_output: T | None = None
            reference_algorithm_output: T | None = None

            start_diagnosis = time.perf_counter()
            for func in algorithm_step.algorithm_a_funcs:
                diagnosis_algorithm_output = func()
            diagnosis_algorithm_time_taken = time.perf_counter() - start_diagnosis

            start_reference = time.perf_counter()
            for func in algorithm_step.algorithm_b_funcs:
                reference_algorithm_output = func()
            reference_algorithm_time_taken = time.perf_counter() - start_reference

            accuracy_passed, accuracy_failure_reason = algorithm_step.accuracy_func(
                diagnosis_algorithm_output, reference_algorithm_output
            )

            step_reports.append(
                AlgorithmStepReport(
                    step_name=algorithm_step.step_name,
                    accuracy_passed=accuracy_passed,
                    accuracy_failure_reason=accuracy_failure_reason,
                    algorithm_a_time_taken_seconds=diagnosis_algorithm_time_taken,
                    algorithm_b_time_taken_seconds=reference_algorithm_time_taken,
                )
            )
        return step_reports

    def diagnosis_comprehensive_report_log(self) -> None:
        """
        Runs the full diagnosis and logs a comprehensive report.

        This report includes a summary and detailed breakdown of both the
        accuracy and performance (timing) for each step of the algorithms.
        """
        step_reports = self.diagnosis_reports_run_and_collect()
        report = self._comprehensive_report_formatter.format_report(step_reports)
        self._logger.info(f"Comprehensive report:\n{report}", separator=self._separator)

    def diagnosis_time_only_report_log(self) -> None:
        """
        Runs the full diagnosis and logs a time-focused report.

        This report analyzes the performance of each algorithm step,
        comparing the execution times of the two versions. Accuracy results
        are collected but not included in the final log output.
        """
        step_reports = self.diagnosis_reports_run_and_collect()
        report = self._time_report_formatter.format_report(step_reports)
        self._logger.info(f"Time-only report:\n{report}", separator=self._separator)

    def diagnosis_accuracy_only_report_log(self) -> None:
        """
        Runs the full diagnosis and logs an accuracy-focused report.

        This report focuses on the correctness of the diagnosis algorithm,
        detailing pass/fail status and failure reasons for each step.
        Timing data is collected but not included in the final log output.
        """
        step_reports = self.diagnosis_reports_run_and_collect()
        report = self._accuracy_report_formatter.format_report(step_reports)
        self._logger.info(f"Accuracy-only report:\n{report}", separator=self._separator)

    #endregion DIAGNOSIS

