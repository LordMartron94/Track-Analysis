import dataclasses


@dataclasses.dataclass(frozen=True)
class AlgorithmStepReport:
    step_name: str
    accuracy_passed: bool
    accuracy_failure_reason: str
    algorithm_a_time_taken_seconds: float
    algorithm_b_time_taken_seconds: float
