from track_analysis.components.md_common_python.py_common.configuration import TomlConfigurationHandler
from track_analysis.components.md_common_python.py_common.logging import HoornLogger, HoornLoggerBuilder, LogType
from track_analysis.components.track_analysis.command_discovery.command_registry import CommandRegistry
from track_analysis.components.track_analysis.configuration.key_mapping import create_schema_to_field_mapping
from track_analysis.components.track_analysis.configuration.version_0 import VERSION_0_SCHEMA, AppConfig
from track_analysis.components.track_analysis.constants import CONFIGURATION_PATH
from track_analysis.components.track_analysis.plugin_loader.plugin_loader import PluginLoader
from track_analysis.components.track_analysis.user_interface.app import App

if __name__ == "__main__":
    sanitized_app_name: str = "TrackAnalysis"
    max_sep_length: int = 60

    builder: HoornLoggerBuilder = HoornLoggerBuilder(
        application_name_sanitized=sanitized_app_name,
        max_separator_length=max_sep_length,
    )

    setup_logger: HoornLogger = (builder
                                 .build_console_output()
                                 .get_logger(LogType.INFO)
                                 )

    toml_config_handler: TomlConfigurationHandler = TomlConfigurationHandler(setup_logger)
    (toml_config_handler
     .append_schema_from_dict(
        schema_definition=VERSION_0_SCHEMA,
        associated_model=AppConfig,
        key_mapping=create_schema_to_field_mapping(
            schema=VERSION_0_SCHEMA,
        ))
     )

    config: AppConfig = toml_config_handler.load_and_instantiate(CONFIGURATION_PATH, create_schema_to_field_mapping(VERSION_0_SCHEMA))

    min_log_level = LogType.INFO

    if config.development.debug:
        min_log_level = LogType.DEBUG

        if config.development.verbose:
            min_log_level = LogType.TRACE

    builder.reset()
    main_logger = builder \
        .build_gui_output() \
        .build_file_based_output(
        create_directory=True, use_combined=config.development.logging.create_combined_logs, max_logs_to_keep=config.development.logging.max_logs_to_keep, buffer_limit=config.development.logging.file_output_buffer_limit
    ).get_logger(
        min_level=min_log_level
    )

    command_registry: CommandRegistry = CommandRegistry(main_logger)
    plugin_loader: PluginLoader = PluginLoader(main_logger, command_registry)
    plugin_loader.load(group_name=config.internal.plugin_group_name)

    app: App = App(main_logger, config, command_registry)
    app.run()
