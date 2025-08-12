import pprint
from typing import List

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.commands.command_interface import ICommand


class CommandRegistry:
    """Stores all the provided commands from plugins."""
    def __init__(self, logger: HoornLogger):
        self._logger: HoornLogger = logger
        self._separator: str = self.__class__.__name__
        self._commands: List[ICommand] = []

    def register_command(self, command: ICommand):
        if command not in self._commands:
            self._logger.debug(f"Registering command:\n{pprint.pformat(command)}", separator=self._separator)
            self._commands.append(command)
        else:
            self._logger.debug(f"Command {pprint.pformat(command)} already registered", separator=self._separator)

    def retrieve_commands(self) -> List[ICommand]:
        return self._commands
