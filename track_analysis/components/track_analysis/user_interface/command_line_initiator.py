from typing import List, Callable

from track_analysis.components.md_common_python.py_common.cli_framework import CommandLineInterface
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.command_discovery.command_registry import CommandRegistry
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig
from track_analysis.components.track_analysis.command_discovery.command_interface import ICommand
from track_analysis.components.track_analysis.user_interface.factory.command_factory import CommandFactory


class CommandLineInitiator:
    """Initiates the command line utility."""
    def __init__(self,
                 logger: HoornLogger,
                 app_config: AppConfig,
                 exit_function: Callable,
                 registry: CommandRegistry):
        self._logger = logger
        self._separator: str = self.__class__.__name__
        command_factory: CommandFactory = CommandFactory(
            logger,
            app_config,
            registry
        )

        self._commands: List[ICommand] = command_factory.get_commands()

        self._command_interface: CommandLineInterface = CommandLineInterface(
            self._logger,
            exit_command=exit_function,
        )

    def initialize(self) -> CommandLineInterface:
        for command in self._commands:
            self._command_interface.add_command(
                keys=command.keys,
                description=command.description,
                action=command.run,
                arguments=None
            )

        return self._command_interface
