from typing import List

from typing_extensions import runtime_checkable, Protocol

from track_analysis.components.track_analysis.commands.command_interface import ICommand


@runtime_checkable
class CommandProvider(Protocol):
    """Protocol for the command providers."""
    def provide_commands(self) -> List[ICommand]:
        ...

