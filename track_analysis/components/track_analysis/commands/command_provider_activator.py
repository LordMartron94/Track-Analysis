from typing import Any

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.commands.command_registry import CommandRegistry
from track_analysis.components.track_analysis.plugins.protocol.command_provider import CommandProvider


class CommandProviderActivator:
    def __init__(self, logger: HoornLogger, command_registry: CommandRegistry):
        self._logger = logger
        self._separator: str = self.__class__.__name__
        self._command_registry: CommandRegistry = command_registry

    @property
    def key(self) -> str:
        return "command-provider"

    def activate(self, export: Any) -> None:
        if not isinstance(export, CommandProvider):
            self._logger.warning("Export does not satisfy CommandProvider; skipping.", separator=self._separator)
            return

        try:
            for command in export.provide_commands():
                self._command_registry.register_command(command)
            self._logger.info("Registered commands from command-provider.", separator=self._separator)
        except Exception as e:
            self._logger.error(f"Command-provider activation failed: {e!r}", separator=self._separator)
