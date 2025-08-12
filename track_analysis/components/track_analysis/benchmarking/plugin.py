from typing import Protocol, Dict, Any, List

from track_analysis.components.md_common_python.py_common import logging
from track_analysis.components.track_analysis.benchmarking.factory.benchmark_tool_factory import BenchmarkToolFactory
from track_analysis.components.track_analysis.benchmarking.launch_benchmark_tool import LaunchBenchmarkToolCommand
from track_analysis.components.track_analysis.commands.command_interface import ICommand
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig


class RegistryContext(Protocol):
    @property
    def logger(self) -> logging.HoornLogger: ...

    @property
    def configuration(self) -> AppConfig: ...


class CommandProvider:
    def __init__(self, commands: List[ICommand]):
        self._commands: List[ICommand] = commands

    def provide_commands(self) -> List[ICommand]:
        return self._commands


def register(registry_context: RegistryContext) -> Dict[str, Any]:
    factory = BenchmarkToolFactory(
        registry_context.logger,
        registry_context.configuration.development.benchmarking
    )

    command = LaunchBenchmarkToolCommand(
        registry_context.logger,
        factory
    )

    return {
        "command-provider": CommandProvider([command]),
    }
