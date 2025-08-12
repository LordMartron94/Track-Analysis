from typing import Protocol, Dict, Any, List

from track_analysis.components.md_common_python.py_common import logging
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.plugin_handling.activation.protocol.capability_activator import \
    CapabilityActivator
from track_analysis.components.track_analysis.commands.command_provider_activator import CommandProviderActivator
from track_analysis.components.track_analysis.commands.command_registry import CommandRegistry
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig


class RegistryContext(Protocol):
    @property
    def logger(self) -> logging.HoornLogger: ...

    @property
    def configuration(self) -> AppConfig: ...

    @property
    def command_registry(self) -> CommandRegistry: ...


class Plugin:
    def __init__(self, logger: HoornLogger, app_config: AppConfig, command_registry: CommandRegistry):
        self._logger: HoornLogger = logger
        self._app_config: AppConfig = app_config
        self._command_registry: CommandRegistry = command_registry

    def provide_activators(self) -> List[CapabilityActivator]:
        return [CommandProviderActivator(self._logger, self._command_registry)]

    def register(self) -> Dict[str, Any]:
        return {
            "activator-provider": self,
        }


def register(registry_context: RegistryContext) -> Dict[str, Any]:
    plugin = Plugin(registry_context.logger, registry_context.configuration, registry_context.command_registry)
    return plugin.register()
