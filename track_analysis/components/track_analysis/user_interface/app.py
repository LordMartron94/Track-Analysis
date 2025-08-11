import traceback

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig
from track_analysis.components.track_analysis.user_interface.command_initiator import CommandInitiator


class App:
    """The main entry point into the tool."""
    def __init__(self, logger: HoornLogger, configuration: AppConfig):
        self._logger = logger
        self._configuration = configuration
        command_initiator: CommandInitiator = CommandInitiator(logger, configuration, self._on_exit)
        self._command_interface = command_initiator.initialize()

    def run(self) -> None:
        """Runs the application."""
        try:
            self._command_interface.start_listen_loop()
        except KeyboardInterrupt:
            self._on_exit()
        except Exception as e:
            tb = traceback.format_exc()
            self._logger.critical(f"Unhandled exception: {e}\n{tb}")
            return self.run()

    def _on_exit(self) -> None:
        """Called when the application exits."""
        self._logger.info("Application exiting.")
        self._logger.save()
        exit(0)
