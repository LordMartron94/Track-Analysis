from pathlib import Path
from typing import Callable, List

from track_analysis.components.cli_bench.cli_bench.python.python_cli import PythonCliContext, BenchmarkSuite
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import BenchmarkConfig


class PythonCliContextFactory:
    def __init__(self, logger: HoornLogger, benchmark_config: BenchmarkConfig):
        self._logger = logger
        self._benchmark_config = benchmark_config

    def create(self, exit_fn: Callable, suites: List[BenchmarkSuite]) -> PythonCliContext:
        return PythonCliContext(
            benchmark_root_dir=Path(self._benchmark_config.benchmark_dir),
            suites=suites,
            bench_number=self._benchmark_config.number_benchmark_calls,
            bench_repeat=self._benchmark_config.number_benchmark_iterations,
            exit_command=exit_fn
        )
