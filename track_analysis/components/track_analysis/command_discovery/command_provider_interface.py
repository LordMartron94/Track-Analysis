import abc

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.utils.interface_decorator import interface
from track_analysis.components.track_analysis.command_discovery.model.command_context import CommandContext
from track_analysis.components.track_analysis.command_discovery.model.command_descriptor import CommandDescriptor


@interface()
class ICommandProvider:
    def __init__(self, logger: HoornLogger):
        self._logger = logger

    @abc.abstractmethod
    def provide(self, context: CommandContext) -> CommandDescriptor:
        """Provides the command descriptor associated."""
