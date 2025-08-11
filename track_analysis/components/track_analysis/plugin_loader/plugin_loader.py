from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.benchmarking.provide_launch_benchmark_tool import \
    LaunchBenchmarkToolProvider
from track_analysis.components.track_analysis.command_discovery.command_registry import CommandRegistry


class PluginLoader:
    """
    Mimics dll style loading.

    Provides the providers to the registry.
    """

    # TODO - See how to do this automatically.

    def __init__(self,
                 logger: HoornLogger,
                 command_registry: CommandRegistry):
        self._logger = logger
        self._command_registry = command_registry

    def load(self) -> None:
        """Loads all plugins into the registry, preparing the environment."""
        self._command_registry.register(LaunchBenchmarkToolProvider(self._logger))
