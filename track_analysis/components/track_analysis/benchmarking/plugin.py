from typing import Protocol, Dict, Any, List

from track_analysis.components.cli_bench.cli_bench.python.python_cli import BenchmarkSuite
from track_analysis.components.md_common_python.py_common import logging
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.plugin_handling.activation.protocol.capability_activator import \
    CapabilityActivator
from track_analysis.components.track_analysis.benchmarking.benchmark_provider import BenchmarkProvider
from track_analysis.components.track_analysis.benchmarking.factory.benchmark_tool_factory import BenchmarkToolFactory
from track_analysis.components.track_analysis.benchmarking.launch_benchmark_tool import LaunchBenchmarkToolCommand
from track_analysis.components.track_analysis.benchmarking.registry.benchmark_registry import BenchmarkRegistry
from track_analysis.components.track_analysis.commands.command_interface import ICommand
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig


class RegistryContext(Protocol):
    @property
    def logger(self) -> logging.HoornLogger: ...

    @property
    def configuration(self) -> AppConfig: ...

class BenchmarkProviderActivator:
    def __init__(self, logger: HoornLogger, benchmark_registry: BenchmarkRegistry):
        self._logger = logger
        self._separator: str = self.__class__.__name__
        self._benchmark_registry: BenchmarkRegistry = benchmark_registry

    @property
    def key(self) -> str:
        return "benchmark-provider"

    def activate(self, export: BenchmarkProvider) -> None:
        if not isinstance(export, BenchmarkProvider):
            self._logger.warning("Export does not satisfy BenchmarkProvider; skipping.", separator=self._separator)
            return

        try:
            for benchmark_suite in export.provide_benchmark_suites():
                self._benchmark_registry.add(BenchmarkSuite(
                    name=benchmark_suite[0],
                    functions=benchmark_suite[1],
                    settings=benchmark_suite[2],
                    prepare_func=export.prepare_benchmark_suite
                ))
            self._logger.info("Registered benchmarks from benchmark-provider.", separator=self._separator)
        except Exception as e:
            self._logger.error(f"Benchmark-provider activation failed: {e!r}", separator=self._separator)

class Plugin:
    def __init__(self, logger: HoornLogger, app_config: AppConfig):
        self._logger: HoornLogger = logger
        self._app_config: AppConfig = app_config

        self._benchmark_registry: BenchmarkRegistry = BenchmarkRegistry(logger)

        self._benchmark_tool_factory = BenchmarkToolFactory(
            logger,
            app_config.development.benchmarking
        )

    def provide_commands(self) -> List[ICommand]:
        return [self._get_command()]

    def _get_command(self) -> ICommand:
        return LaunchBenchmarkToolCommand(
            self._logger,
            self._benchmark_tool_factory,
            self._benchmark_registry
        )

    def provide_activators(self) -> List[CapabilityActivator]:
        return [BenchmarkProviderActivator(self._logger, self._benchmark_registry)]

    def register(self) -> Dict[str, Any]:
        return {
            "activator-provider": self,
            "command-provider": self,
        }


def register(registry_context: RegistryContext) -> Dict[str, Any]:
    plugin = Plugin(registry_context.logger, registry_context.configuration)
    return plugin.register()
