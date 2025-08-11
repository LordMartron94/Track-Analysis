from track_analysis.components.md_common_python.py_common.logging import HoornLogger, HoornLoggerBuilder, LogType

if __name__ == "__main__":
    sanitized_app_name: str = "TrackAnalysis"
    max_sep_length: int = 50

    builder: HoornLoggerBuilder = HoornLoggerBuilder(
        application_name_sanitized=sanitized_app_name,
        max_separator_length=max_sep_length,
    )

    setup_logger: HoornLogger = (builder
                                 .build_console_output()
                                 .get_logger(LogType.INFO)
                                 )

    setup_logger.info("Hello World")
