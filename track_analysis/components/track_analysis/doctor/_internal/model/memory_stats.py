import dataclasses
from typing import Optional


@dataclasses.dataclass(frozen=True)
class MemoryStats:
    process_rss_before_bytes: int
    process_rss_after_bytes: int
    process_rss_delta_bytes: int
    py_current_bytes: int
    py_peak_bytes: int
    py_alloc_count: int
    gpu_peak_bytes: Optional[int] = None

    nrt_allocs_total: Optional[int] = None
    nrt_frees_total: Optional[int] = None
    nrt_mi_allocs_total: Optional[int] = None
    nrt_mi_frees_total: Optional[int] = None
    nrt_allocs_delta: Optional[int] = None
    nrt_frees_delta: Optional[int] = None
    nrt_mi_allocs_delta: Optional[int] = None
    nrt_mi_frees_delta: Optional[int] = None
