import importlib.metadata
from importlib.metadata import EntryPoint
from typing import Type, Set

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.command_discovery.command_provider_interface import ICommandProvider
from track_analysis.components.track_analysis.command_discovery.command_registry import CommandRegistry

class PluginLoader:
    """
    Discovers and loads plugins using the standard entry point mechanism.
    This version is robust against duplicate plugin discoveries from the environment.
    """

    def __init__(self,
                 logger: HoornLogger,
                 command_registry: CommandRegistry):
        self._logger = logger
        self._command_registry = command_registry
        self._separator: str = self.__class__.__name__

    def load(self, group_name: str = "track_analysis.plugins") -> None:
        """
        Loads all plugins from the given entry point group into the command registry,
        skipping any duplicates.
        """
        self._logger.info(f"Searching for plugins in group: '{group_name}'", separator=self._separator)

        try:
            # Note: entry_points can be a lazy iterator, so we consume it into a list
            entry_points = list(importlib.metadata.entry_points(group=group_name))
        except importlib.metadata.PackageNotFoundError:
            self._logger.warning(f"No entry point group found for '{group_name}'. Is it defined in a pyproject.toml?", separator=self._separator)
            return

        if not entry_points:
            self._logger.info("No plugins found.", separator=self._separator)
            return

        # --- De-duplication Logic ---
        registered_plugin_names: Set[str] = set()
        for ep in entry_points:
            # If we've already handled a plugin with this name, skip the duplicate.
            if ep.name in registered_plugin_names:
                self._logger.debug(f"Skipping duplicate discovery of plugin '{ep.name}'.", separator=self._separator)
                continue

            # Load and register the plugin as normal.
            self._load_and_register_plugin(ep)
            # Add the name to our set to detect future duplicates.
            registered_plugin_names.add(ep.name)

    def _load_and_register_plugin(self, entry_point: EntryPoint):
        """Helper to load a single plugin and handle potential errors."""
        try:
            plugin_class: Type[ICommandProvider] = entry_point.load()
            provider_instance = plugin_class(self._logger)

            self._command_registry.register(provider_instance)
            self._logger.info(f"Successfully registered plugin '{entry_point.name}'.", separator=self._separator)

        except Exception as e:
            self._logger.error(f"Failed to load or register plugin '{entry_point.name}': {e}", separator=self._separator)
