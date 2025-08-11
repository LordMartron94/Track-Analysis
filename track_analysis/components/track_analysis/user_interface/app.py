import traceback

from track_analysis.components.md_common_python.py_common.cli_framework import CommandLineInterface
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig


class App:
    """The main entry point into the tool."""
    def __init__(self, logger: HoornLogger, configuration: AppConfig):
        self._logger = logger
        self._configuration = configuration

        self._command_interface: CommandLineInterface = CommandLineInterface(
            self._logger,
            exit_command=lambda: self.on_exit(),
        )

    def run(self) -> None:
        """Runs the application."""
        try:
            self._command_interface.start_listen_loop()
        except KeyboardInterrupt:
            self.on_exit()
        except Exception as e:
            tb = traceback.format_exc()
            self._logger.critical(f"Unhandled exception: {e}\n{tb}")
            return self.run()

    def on_exit(self) -> None:
        """Called when the application exits."""
        self._logger.info("Application exiting.")
        self._logger.save()
        exit(0)
