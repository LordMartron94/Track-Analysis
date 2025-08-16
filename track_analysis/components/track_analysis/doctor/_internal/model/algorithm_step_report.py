import dataclasses
from typing import Optional

from track_analysis.components.track_analysis.doctor._internal.model.memory_stats import MemoryStats


@dataclasses.dataclass(frozen=True)
class AlgorithmStepReport:
    step_name: str
    accuracy_passed: bool
    accuracy_failure_reason: str
    algorithm_a_time_taken_seconds: float
    algorithm_b_time_taken_seconds: float
    algorithm_a_memory: Optional[MemoryStats] = None
    algorithm_b_memory: Optional[MemoryStats] = None
