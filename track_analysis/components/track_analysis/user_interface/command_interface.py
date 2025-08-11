from abc import abstractmethod
from typing import List

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.utils.interface_decorator import interface


@interface()
class ICommand:
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._separator: str = self.__class__.__name__

    @property
    @abstractmethod
    def keys(self) -> List[str]:
        """Retrieves the keys associated with this command."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Retrieves the description associated with this command."""

    @abstractmethod
    def run(self) -> None:
        """Executes the command."""
