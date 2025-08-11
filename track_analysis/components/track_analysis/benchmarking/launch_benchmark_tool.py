from typing import List

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.command_discovery.command_interface import ICommand
from track_analysis.components.track_analysis.benchmarking.factory.benchmark_tool_factory import BenchmarkToolFactory


class LaunchBenchmarkToolCommand(ICommand):
    """Command to launch the benchmark tooling."""

    def __init__(self,
                 logger: HoornLogger,
                 benchmark_tool_factory: BenchmarkToolFactory) -> None:
        super().__init__(logger)
        self._benchmark_tool = benchmark_tool_factory.create(self._exit_benchmark_tool, [])

    @property
    def keys(self) -> List[str]:
        return ["launch_benchmark_suite", "lbs"]

    @property
    def description(self) -> str:
        return "Launches the benchmark suite tool."

    def run(self) -> None:
        self._benchmark_tool.start()

    def _exit_benchmark_tool(self):
        self._benchmark_tool.exit()
