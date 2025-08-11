from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.benchmarking.factory.benchmark_tool_factory import BenchmarkToolFactory
from track_analysis.components.track_analysis.benchmarking.launch_benchmark_tool import LaunchBenchmarkToolCommand
from track_analysis.components.track_analysis.command_discovery.command_provider_interface import ICommandProvider
from track_analysis.components.track_analysis.command_discovery.model.command_context import CommandContext
from track_analysis.components.track_analysis.command_discovery.model.command_descriptor import CommandDescriptor


class LaunchBenchmarkToolProvider(ICommandProvider):
    def __init__(self, logger: HoornLogger):
        super().__init__(logger)
        self._benchmark_tool_factory: BenchmarkToolFactory | None = None

    def _factory(self) -> LaunchBenchmarkToolCommand:
        return LaunchBenchmarkToolCommand(
            self._logger,
            self._benchmark_tool_factory
        )

    def provide(self, context: CommandContext) -> CommandDescriptor:
        self._benchmark_tool_factory = BenchmarkToolFactory(
            self._logger,
            context.app_config.development.benchmarking
        )

        return CommandDescriptor(
            factory=self._factory
        )
