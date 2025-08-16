import dataclasses
from typing import Optional


@dataclasses.dataclass(frozen=True)
class ReportStats:
    passed_count: int
    failed_count: int
    total_steps: int

    total_time_a: float
    total_time_b: Optional[float]

    total_rss_delta_a_bytes: int
    total_rss_delta_b_bytes: Optional[int]

    total_py_peak_a_bytes: int
    total_py_peak_b_bytes: Optional[int]

    total_gpu_peak_a_bytes: int
    total_gpu_peak_b_bytes: Optional[int]

    has_reference: bool
