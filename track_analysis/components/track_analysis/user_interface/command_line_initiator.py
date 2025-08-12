from typing import List, Callable

from track_analysis.components.md_common_python.py_common.cli_framework import CommandLineInterface
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.commands.command_interface import ICommand
from track_analysis.components.track_analysis.commands.command_registry import CommandRegistry


class CommandLineInitiator:
    """Initializes the command line."""
    def __init__(self, logger: HoornLogger, command_registry: CommandRegistry):
        self._logger: HoornLogger = logger
        self._separator: str = self.__class__.__name__

        self._commands: List[ICommand] = command_registry.retrieve_commands()

        self._logger.trace(f"Successfully initialized.", separator=self._separator)

    def initialize(self, exit_fn: Callable) -> CommandLineInterface:
        """Initializes the command line."""
        interface: CommandLineInterface = CommandLineInterface(
            self._logger,
            exit_command=exit_fn
        )

        for command in self._commands:
            interface.add_command(
                keys=command.keys,
                description=command.description,
                action=command.run,
                arguments=None,
                category=command.category,
            )

        return interface
