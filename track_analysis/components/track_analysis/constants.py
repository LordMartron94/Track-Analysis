from pathlib import Path

ROOT = Path(__file__).parent.parent.parent.parent

CONFIGURATION_PATH: Path = ROOT / "configuration.toml"
DEFAULT_BENCHMARK_DIR: Path = ROOT / "track_analysis" / "benchmarks"

PACKAGE_DIRECTORY: Path = ROOT / "track_analysis" / "components" / "track_analysis"
TEST_DIRECTORY = ROOT / "track_analysis" / "tests"
