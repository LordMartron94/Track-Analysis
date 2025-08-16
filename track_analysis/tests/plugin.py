from typing import Protocol, Dict, Any, List, Callable, Tuple


from track_analysis.components.md_common_python.py_common import logging
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig
from track_analysis.tests.benchmarks.audio_reading_suite import AudioReadingBenchmarkSuite
from track_analysis.tests.benchmarks.benchmark_suite_interface import IBenchmarkSuite
from track_analysis.tests.benchmarks.hpss_suite import HPSSBenchmarkSuite
from track_analysis.tests.benchmarks.median_filtering_suite import MedianFilteringSuite
from track_analysis.tests.benchmarks.power_spectrogram_binary_masking_suite import PowerSpectrogramBinaryMaskingSuite
from track_analysis.tests.benchmarks.stft_suite import STFTSuite


class RegistryContext(Protocol):
    @property
    def logger(self) -> logging.HoornLogger: ...

    @property
    def configuration(self) -> AppConfig: ...


class Plugin:
    def __init__(self, logger: HoornLogger, app_config: AppConfig):
        self._logger: HoornLogger = logger
        self._app_config: AppConfig = app_config

        self._benchmark_suites: List[IBenchmarkSuite] = [
            AudioReadingBenchmarkSuite(logger),
            STFTSuite(logger),
            MedianFilteringSuite(logger),
            PowerSpectrogramBinaryMaskingSuite(logger),
            HPSSBenchmarkSuite(logger),
        ]

    def prepare_benchmark_suite(self, category: str) -> None:
        for suite in self._benchmark_suites:
            if suite.benchmark_suite_name == category:
                suite.prepare()

    def provide_benchmark_suites(self) -> List[Tuple[str, List[Callable], Tuple[int, int | str, int, bool, bool, int]]]:
        suites: List[Tuple[str, List[Callable], Tuple[int, int | str, int, bool, bool, int]]] = []

        for suite in self._benchmark_suites:
            suites.append((suite.benchmark_suite_name, suite.get_methods(), suite.benchmark_settings))

        return suites

    def register(self) -> Dict[str, Any]:
        return {
            "benchmark-provider": self,
        }


def register(registry_context: RegistryContext) -> Dict[str, Any]:
    plugin = Plugin(registry_context.logger, registry_context.configuration)
    return plugin.register()
