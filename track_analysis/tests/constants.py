from pathlib import Path

from track_analysis.components.md_common_python.py_common.logging import HoornLoggerBuilder, HoornLogger, LogType

TEST_PATH: Path = Path(r"W:\media\music\[02] organized\[01] hq\Classical\Ludovico Einaudi\Elegy For The Arctic\01 Elegy for the Arctic.flac")
# TEST_PATH: Path = Path(r"W:\media\music\[02] organized\[01] hq\Reggae\Damian Marley\Stony Hill (Explicit)\03 Damian 'Jr. Gong' Marley - Nail Pon Cross.flac")

logger_builder: HoornLoggerBuilder = HoornLoggerBuilder(
    application_name_sanitized="BenchmarkTests",
    max_separator_length=50
)

LOGGER: HoornLogger = logger_builder.build_console_output().get_logger(min_level=LogType.DEBUG)

PROFILE_PATH: Path = Path(r"X:\Track Analysis\track_analysis\profiling")
