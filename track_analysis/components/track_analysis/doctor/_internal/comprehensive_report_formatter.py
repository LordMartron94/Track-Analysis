from typing import List

from track_analysis.components.track_analysis.doctor._internal.accuracy_report_formatter import AccuracyReportFormatter
from track_analysis.components.track_analysis.doctor._internal.base_report_formatter import BaseReportFormatter
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_report import AlgorithmStepReport
from track_analysis.components.track_analysis.doctor._internal.model.report_stats import ReportStats
from track_analysis.components.track_analysis.doctor._internal.performance_formatter import PerformanceReportFormatter

class ComprehensiveReportFormatter(BaseReportFormatter):
    def __init__(self):
        super().__init__()
        self._accuracy_report_formatter = AccuracyReportFormatter()
        self._performance_report_formatter = PerformanceReportFormatter()

    def _get_report_title(self) -> str:
        return "Comprehensive Algorithm Health Report"

    def _get_details_title(self) -> str:
        return "Detailed Step Analysis"

    def _format_summary(self, stats: ReportStats) -> str:
        acc = self._accuracy_report_formatter._format_summary(stats)
        perf = self._performance_report_formatter._format_summary(stats)
        return "\n\n".join([acc, "--- Performance Summary ---\n" + "\n".join(perf.splitlines())])

    def _format_details(self, step_reports: List[AlgorithmStepReport]) -> str:
        acc_details = self._accuracy_report_formatter._format_details(step_reports)
        perf_details = self._performance_report_formatter._format_details(step_reports)
        return "--- ACCURACY ---\n\n" + acc_details + "\n\n--- PERFORMANCE ---\n\n" + perf_details
