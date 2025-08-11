from dataclasses import dataclass
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig

@dataclass(frozen=True)
class CommandContext:
    logger: HoornLogger
    app_config: AppConfig
