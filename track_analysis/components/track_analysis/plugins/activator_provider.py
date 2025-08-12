from typing import Iterable

from typing_extensions import runtime_checkable, Protocol

from track_analysis.components.md_common_python.py_common.plugin_handling.activation.protocol.capability_activator import \
    CapabilityActivator


@runtime_checkable
class ActivatorProvider(Protocol):
    def provide_activators(self) -> Iterable[CapabilityActivator]: ...
