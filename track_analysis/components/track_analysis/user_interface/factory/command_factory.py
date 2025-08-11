from typing import List

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.command_discovery.command_registry import CommandRegistry
from track_analysis.components.track_analysis.command_discovery.model.command_context import CommandContext
from track_analysis.components.track_analysis.command_discovery.model.command_descriptor import CommandDescriptor
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig
from track_analysis.components.track_analysis.command_discovery.command_interface import ICommand


class CommandFactory:
    def __init__(self,
                 logger: HoornLogger,
                 app_config: AppConfig,
                 registry: CommandRegistry):
        self._logger = logger
        self._separator: str = self.__class__.__name__
        self._registry: CommandRegistry = registry
        self._context: CommandContext = CommandContext(logger, app_config)

    def get_commands(self) -> List[ICommand]:
        descriptors: List[CommandDescriptor] = self._registry.discover(context=self._context)
        return [descriptor.factory() for descriptor in descriptors]
