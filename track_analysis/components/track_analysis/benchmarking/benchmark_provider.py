from typing import List, Callable, Tuple

from typing_extensions import runtime_checkable, Protocol


@runtime_checkable
class BenchmarkProvider(Protocol):
    """Protocol for the benchmark providers."""
    def provide_benchmark_suites(self) -> List[Tuple[str, List[Callable], Tuple[int, int | str, int, bool, bool, int]]]:
        ...

    def prepare_benchmark_suite(self, category: str) -> None:
        ...
