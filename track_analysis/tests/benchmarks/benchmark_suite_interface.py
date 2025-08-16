from abc import abstractmethod
from typing import Callable, List, Tuple

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.utils.interface_decorator import interface


@interface()
class IBenchmarkSuite:
    def __init__(self, logger: HoornLogger):
        self._logger: HoornLogger = logger

    @abstractmethod
    def prepare(self) -> None:
        """Performs the preparation steps for the benchmarking suite."""

    @property
    @abstractmethod
    def benchmark_settings(self) -> Tuple[int, int | str, int, bool, bool, int]:
        """Retrieves the settings for the benchmark configuration.

        (repetitions, calls [number or 'auto'], threads, pin affinity, measure memory, memory probe runs)"""

    @property
    @abstractmethod
    def benchmark_suite_name(self) -> str:
        """The suite category name."""

    @abstractmethod
    def get_methods(self) -> List[Callable]:
        """Retrieves the methods to be benchmarked."""
