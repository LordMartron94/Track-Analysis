from typing import NamedTuple


class ReportStats(NamedTuple):
    """A simple data structure to hold summary statistics."""
    passed_count: int
    failed_count: int
    total_steps: int
    total_time_a: float
    total_time_b: float
