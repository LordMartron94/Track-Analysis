from typing import List, Callable

from track_analysis.components.cli_bench.cli_bench.python.python_cli import BenchmarkSuite
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import BenchmarkConfig
from track_analysis.components.track_analysis.user_interface.adapter.benchmark_tool import BenchmarkTool, \
    PythonCLIBenchmarkTool
from track_analysis.components.track_analysis.user_interface.factory.python_cli_context_factory import \
    PythonCliContextFactory


class BenchmarkToolFactory:
    """Factory class for benchmark tooling."""
    def __init__(self, logger: HoornLogger, benchmark_config: BenchmarkConfig) -> None:
        self._logger = logger
        self._tool_context_factory: PythonCliContextFactory = PythonCliContextFactory(self._logger, benchmark_config)

    def create(self, exit_fn: Callable, benchmark_suites: List[BenchmarkSuite]) -> BenchmarkTool:
        context = self._tool_context_factory.create(exit_fn, benchmark_suites)
        return PythonCLIBenchmarkTool(
            self._logger,
            context,
        )

