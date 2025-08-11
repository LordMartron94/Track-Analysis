from dataclasses import dataclass, field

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
            }
        }
    }
}

@dataclass
class DevelopmentConfig:
    """Models the 'Development' configuration section."""
    debug: bool = False
    verbose: bool = False

@dataclass
class AppConfig:
    """Models the entire v0.0.0 configuration schema."""
    version: str

    development: DevelopmentConfig = field(default_factory=DevelopmentConfig)
