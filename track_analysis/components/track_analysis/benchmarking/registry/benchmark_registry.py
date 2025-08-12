from typing import List

from track_analysis.components.cli_bench.cli_bench.python.python_cli import BenchmarkSuite
from track_analysis.components.md_common_python.py_common.logging import HoornLogger


class BenchmarkRegistry:
    """Keeps track of all the different benchmark suites."""

    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        self._suites: List[BenchmarkSuite] = []

        self._logger.trace("Successfully initialized.", separator=self._separator)

    def add(self, suite: BenchmarkSuite) -> None:
        if suite not in self._suites:
            self._suites.append(suite)

    def retrieve(self) -> List[BenchmarkSuite]:
        return self._suites
