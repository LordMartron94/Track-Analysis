from pathlib import Path
from typing import List

from track_analysis.components.cli_bench.cli_bench.python.python_cli import PythonCliContext, PythonCLI
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import BenchmarkConfig
from track_analysis.components.track_analysis.user_interface.command_interface import ICommand


class LaunchBenchmarkToolCommand(ICommand):
    """Command to launch the benchmark tooling."""

    def __init__(self, logger: HoornLogger, benchmark_config: BenchmarkConfig):
        super().__init__(logger)
        command_context = PythonCliContext(
            benchmark_root_dir=Path(benchmark_config.benchmark_dir),
            suites=[],
            bench_number=benchmark_config.number_benchmark_calls,
            bench_repeat=benchmark_config.number_benchmark_iterations,
            exit_command=self._exit_benchmark_tool
        )

        self._benchmark_tool: PythonCLI = PythonCLI(
            logger=self._logger,
            context=command_context,
        )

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
