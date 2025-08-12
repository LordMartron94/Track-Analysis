import pprint

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.plugin_handling.activation.capability_router import \
    CapabilityRouter
from track_analysis.components.md_common_python.py_common.plugin_handling.discovery.model.report import DiscoveryReport
from track_analysis.components.md_common_python.py_common.plugin_handling.discovery.plugin_discoverer import \
    PluginDiscoverer
from track_analysis.components.md_common_python.py_common.plugin_handling.loading.loader import PluginLoader
from track_analysis.components.track_analysis.commands.command_provider_activator import CommandProviderActivator
from track_analysis.components.track_analysis.commands.command_registry import CommandRegistry
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig
from track_analysis.components.track_analysis.constants import PACKAGE_DIRECTORY
from track_analysis.components.track_analysis.plugins.protocol.command_provider import CommandProvider
from track_analysis.components.track_analysis.plugins.registration_context import RegistrationContext


class PluginOrchestrator:
    """Orchestrates the process of loading plugins."""

    def __init__(self, logger: HoornLogger, app_config: AppConfig, command_registry: CommandRegistry):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        self._plugin_discoverer: PluginDiscoverer = PluginDiscoverer(logger)
        self._plugin_loader: PluginLoader = PluginLoader(logger, capability_contracts={
            "command-provider": CommandProvider
        })
        self._router: CapabilityRouter = CapabilityRouter(logger, activators=[
            CommandProviderActivator(logger, command_registry)
        ])
        self._registration_context: RegistrationContext = RegistrationContext(logger, app_config)


    def load(self):
        report: DiscoveryReport = self._plugin_discoverer.discover_plugins_json(PACKAGE_DIRECTORY, "plugin.json")
        self._logger.debug(f"Discovery report:\n{pprint.pformat(report)}", separator=self._separator)

        for descriptor in report.accepted:
            plugin, failure = self._plugin_loader.load(descriptor, self._registration_context)

            if failure:
                self._logger.warning(f"Failed to load plugin:\n{pprint.pformat(failure)}", separator=self._separator)
            if plugin:
                self._logger.debug(f"Loaded plugin:\n{pprint.pformat(plugin)}", separator=self._separator)
                self._router.activate_all(
                    plugin.exports
                )
