import dataclasses
from typing import Callable, List, Tuple, TypeVar, Generic, Optional

T = TypeVar("T")

@dataclasses.dataclass(frozen=True)
class AlgorithmStepMapEntry(Generic[T]):
    step_name: str
    algorithm_a_funcs: List[Callable[[], T]]
    algorithm_b_funcs: Optional[List[Callable[[], T]]] = None
    accuracy_func: Optional[Callable[[T, T], Tuple[bool, str]]] = None
