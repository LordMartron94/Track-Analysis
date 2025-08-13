from pathlib import Path

from track_analysis.components.md_common_python.py_common.logging import HoornLoggerBuilder, HoornLogger, LogType

TEST_PATH: Path = Path(r"W:\media\music\[02] organized\[01] hq\Classical\Ludovico Einaudi\Elegy For The Arctic\01 Elegy for the Arctic.flac")

logger_builder: HoornLoggerBuilder = HoornLoggerBuilder(
    application_name_sanitized="BenchmarkTests"
)

LOGGER: HoornLogger = logger_builder.build_console_output().get_logger(min_level=LogType.DEBUG)
