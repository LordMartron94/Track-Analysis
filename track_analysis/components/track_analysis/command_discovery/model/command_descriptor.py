from dataclasses import dataclass
from typing import Callable

from track_analysis.components.track_analysis.command_discovery.command_interface import ICommand


@dataclass(frozen=True)
class CommandDescriptor:
    factory: Callable[[], ICommand]
    """Constructs the command."""
