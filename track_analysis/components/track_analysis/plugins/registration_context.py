from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig


class RegistrationContext:
    def __init__(self, logger: HoornLogger, configuration: AppConfig):
        self._logger = logger
        self._separator = self.__class__.__name__
        self._configuration = configuration

    @property
    def logger(self) -> HoornLogger:
        return self._logger

    @property
    def configuration(self) -> AppConfig:
        return self._configuration
