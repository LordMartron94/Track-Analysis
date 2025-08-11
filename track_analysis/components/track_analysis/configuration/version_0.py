from dataclasses import dataclass, field

from track_analysis.components.track_analysis.constants import DEFAULT_BENCHMARK_DIR

VERSION_0_SCHEMA = {
    "version": "v0.0.0",
    "elements": {
        "version": {"type": str, "required": True},
    },
    "sections": {
        "Development": {
            "required": False,
            "elements": {
                "Debug": {"type": bool, "default": False, "required": False},
                "Verbose": {"type": bool, "default": False, "required": False},
            },
            "sub-sections": {
                "Logging": {
                    "required": False,
                    "elements": {
                        "CreateCombinedLogs": {"type": bool, "default": True, "required": False},
                        "MaxLogsToKeep": {"type": int, "default": 30, "required": False},
                        "FileOutputBufferLimit": {"type": int, "default": 1500, "required": False},
                    }
                },
                "Benchmarking": {
                    "required": False,
                    "elements": {
                        "BenchmarkDir": {"type": str, "required": True},
                        "NumberBenchmarkCalls": {"type": int, "required": False, "default": 1000},
                        "NumberBenchmarkIterations": {"type": int, "required": False, "default": 10}
                    }
                }
            }
        },
        "Internal": {
            "required": False,
            "elements": {
                "LoadingConfigGroup": {"type": str, "required": False, "default": "track_analysis.commands"},
            }
        }
    }
}

@dataclass
class BenchmarkConfig:
    benchmark_dir: str = str(DEFAULT_BENCHMARK_DIR)

    number_benchmark_calls: int = 1000
    """The number of times to execute a given method per benchmark iteration."""

    number_benchmark_iterations: int = 10
    """The amount of times to run a single benchmark."""

@dataclass
class LoggingConfig:
    create_combined_logs: bool = True
    max_logs_to_keep: int = 30
    file_output_buffer_limit: int = 1500

@dataclass
class DevelopmentConfig:
    """Models the 'Development' configuration section."""
    debug: bool = False
    verbose: bool = False
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    benchmarking: BenchmarkConfig = field(default_factory=BenchmarkConfig)

@dataclass
class InternalConfig:
    """Internal configuration."""
    loading_config_group: str = "track_analysis.commands"

@dataclass
class AppConfig:
    """Models the entire v0.0.0 configuration schema."""
    version: str

    development: DevelopmentConfig = field(default_factory=DevelopmentConfig)
    internal: InternalConfig = field(default_factory=InternalConfig)
