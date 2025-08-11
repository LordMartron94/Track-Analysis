from typing import List

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig
from track_analysis.components.track_analysis.user_interface.command_interface import ICommand
from track_analysis.components.track_analysis.user_interface.commands.launch_benchmark_tool import \
    LaunchBenchmarkToolCommand
from track_analysis.components.track_analysis.user_interface.factory.benchmark_tool_factory import BenchmarkToolFactory


class CommandFactory:
    def __init__(self, logger: HoornLogger, app_config: AppConfig):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        benchmark_tool_factory: BenchmarkToolFactory = BenchmarkToolFactory(logger, app_config.development.benchmarking)

        self._commands: List[ICommand] = [
            LaunchBenchmarkToolCommand(logger=self._logger, benchmark_tool_factory=benchmark_tool_factory),
        ]

    def get_commands(self) -> List[ICommand]:
        return self._commands
