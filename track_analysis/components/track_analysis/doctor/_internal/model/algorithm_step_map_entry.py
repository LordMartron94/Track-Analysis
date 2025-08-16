import dataclasses
from typing import Callable, List, Tuple, TypeVar, Generic

T = TypeVar("T")

@dataclasses.dataclass(frozen=True)
class AlgorithmStepMapEntry(Generic[T]):
    algorithm_a_funcs: List[Callable[[], T]]
    algorithm_b_funcs: List[Callable[[], T]]
    accuracy_func: Callable[[T, T], Tuple[bool, str]]
    step_name: str
