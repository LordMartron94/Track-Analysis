from typing import NamedTuple


class ReportStats(NamedTuple):
    """A simple data structure to hold summary statistics."""
    passed_count: int
    failed_count: int
    total_steps: int
    total_time_a: float
    total_time_b: float
    total_rss_delta_a_bytes: int
    total_rss_delta_b_bytes: int
    total_py_peak_a_bytes: int
    total_py_peak_b_bytes: int
    total_gpu_peak_a_bytes: int
    total_gpu_peak_b_bytes: int
