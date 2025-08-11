from importlib.metadata import entry_points
from typing import List

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.command_discovery.command_provider_interface import ICommandProvider
from track_analysis.components.track_analysis.command_discovery.model.command_context import CommandContext
from track_analysis.components.track_analysis.command_discovery.model.command_descriptor import CommandDescriptor


class CommandRegistry:
    """Allows for run-time gathering of commands."""
    def __init__(self, logger: HoornLogger, group: str):
        self._logger = logger
        self._group = group
        self._separator: str = self.__class__.__name__
        self._providers: List[ICommandProvider] = []

    def register(self, provider: ICommandProvider) -> None:
        """Registers a command provider to the registry, to later be discovered."""
        self._providers.append(provider)

    def discover(self, context: CommandContext) -> List[CommandDescriptor]:
        """Discovers all registered commands."""
        descriptors: List[CommandDescriptor] = []

        for provider in self._providers:
            descriptors.append(provider.provide(context))

        # noinspection PyBroadException
        try:
            eps = entry_points()
            group_eps = eps.select(group=self._group)
            for ep in group_eps:
                provider: ICommandProvider = ep.load()
                descriptors.append(provider.provide(context))
        except Exception:
            pass

        return descriptors

