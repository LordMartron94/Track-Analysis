import pprint
from collections import defaultdict
from typing import Iterable, Dict, Any, List

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.plugin_handling.activation.capability_router import CapabilityRouter
from track_analysis.components.md_common_python.py_common.plugin_handling.activation.protocol.capability_activator import CapabilityActivator
from track_analysis.components.md_common_python.py_common.plugin_handling.discovery.model.descriptor import PluginDescriptor
from track_analysis.components.md_common_python.py_common.plugin_handling.discovery.model.report import DiscoveryReport
from track_analysis.components.md_common_python.py_common.plugin_handling.discovery.plugin_discoverer import PluginDiscoverer
from track_analysis.components.md_common_python.py_common.plugin_handling.loading.loader import PluginLoader
from track_analysis.components.md_common_python.py_common.plugin_handling.loading.model.loaded_plugin import LoadedPlugin
from track_analysis.components.track_analysis.benchmarking.benchmark_provider import BenchmarkProvider
from track_analysis.components.track_analysis.commands.command_provider import CommandProvider
from track_analysis.components.track_analysis.commands.command_registry import CommandRegistry
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig
from track_analysis.components.track_analysis.constants import PACKAGE_DIRECTORY, TEST_DIRECTORY
from track_analysis.components.track_analysis.plugins.activator_provider import ActivatorProvider
from track_analysis.components.track_analysis.plugins.registration_context import RegistrationContext


class PluginOrchestrator:
    """Orchestrates discovery → load → validate → activation with dynamic activators."""

    def __init__(self, logger: HoornLogger, app_config: AppConfig, command_registry: CommandRegistry):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        self._discoverer: PluginDiscoverer = PluginDiscoverer(logger)
        self._loader: PluginLoader = PluginLoader(
            logger,
            capability_contracts={
                "activator-provider": ActivatorProvider,
                "benchmark-provider": BenchmarkProvider,
                "command-provider":   CommandProvider,
            }
        )
        self._router: CapabilityRouter = CapabilityRouter(
            logger,
            dependencies={"command-provider": {"benchmark-provider"}},
        )
        self._registration: RegistrationContext = RegistrationContext(logger, app_config, command_registry)

    def load(self) -> None:
        self._logger.debug(f"Loading Plugins...", separator=self._separator)
        report: DiscoveryReport = self._discoverer.discover_plugins_json(PACKAGE_DIRECTORY, "plugin.json")
        test_report: DiscoveryReport = self._discoverer.discover_plugins_json(TEST_DIRECTORY, "plugin.json")

        report = DiscoveryReport(
            accepted=report.accepted+test_report.accepted,
            rejected=report.rejected+test_report.rejected,
        )

        self._logger.debug(f"Discovery report:\n{pprint.pformat(report)}", separator=self._separator)

        pending: Dict[str, List[Any]] = defaultdict(list)

        for descriptor in report.accepted:
            loaded = self._load_descriptor(descriptor)
            if loaded is None:
                continue

            self._register_activators_from_plugin(loaded)
            self._queue_non_activator_exports(loaded, pending)

        self._activate_pending(pending)
        self._logger.debug(f"Done Plugins.", separator=self._separator)

    # ------------------------ helpers ------------------------

    def _load_descriptor(self, descriptor: PluginDescriptor) -> LoadedPlugin | None:
        plugin, failure = self._loader.load(descriptor, self._registration)
        if failure:
            self._logger.warning(f"Failed to load plugin:\n{pprint.pformat(failure)}", separator=self._separator)
            return None
        if not plugin:
            return None
        self._logger.debug(f"Loaded plugin:\n{pprint.pformat(plugin)}", separator=self._separator)
        return plugin

    def _register_activators_from_plugin(self, loaded: LoadedPlugin) -> None:
        provider = loaded.exports.get("activator-provider")
        if provider and isinstance(provider, ActivatorProvider):
            try:
                activators: Iterable[CapabilityActivator] = provider.provide_activators()
                self._router.register_many(activators)
                self._logger.info(
                    f"Registered dynamic activators from '{loaded.descriptor.name}'.",
                    separator=self._separator
                )
            except Exception as e:
                self._logger.error(
                    f"Activator provider error in '{loaded.descriptor.name}': {e!r}",
                    separator=self._separator
                )

    @staticmethod
    def _queue_non_activator_exports(loaded: LoadedPlugin, pending: Dict[str, List[Any]]) -> None:
        for key, obj in loaded.exports.items():
            if key != "activator-provider":
                pending[key].append(obj)

    def _activate_pending(self, pending: Dict[str, List[Any]]) -> None:
        for key in self._router.topo_order(set(pending.keys())):
            for obj in pending[key]:
                self._router.activate_all({key: obj})
