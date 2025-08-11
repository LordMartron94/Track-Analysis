from abc import abstractmethod

from track_analysis.components.cli_bench.cli_bench.python.python_cli import PythonCliContext, PythonCLI
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.utils.interface_decorator import interface


@interface()
class BenchmarkTool:
    """Benchmark adapter so we can easily switch out backends in the future."""
    def __init__(self, logger: HoornLogger):
        self._logger = logger

    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def exit(self) -> None:
        ...

class PythonCLIBenchmarkTool(BenchmarkTool):
    def __init__(self, logger: HoornLogger, context: PythonCliContext):
        super().__init__(logger)
        self._benchmark_tool: PythonCLI = PythonCLI(
            logger=self._logger,
            context=context,
        )

    def start(self) -> None:
        self._benchmark_tool.start()

    def exit(self) -> None:
        self._benchmark_tool.exit()
