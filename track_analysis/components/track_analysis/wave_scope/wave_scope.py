import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.components.track_analysis.wave_scope.model.plot_data import PlotData
from track_analysis.components.track_analysis.wave_scope.plot_navigator import PlotNavigator


class WaveScope:
    """High-Level API for visualizing audio."""
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._wave_core: WaveCore = WaveCore(logger)
        self._plot_pages = []
        self._logger.trace("Successfully initialized.", separator=self.__class__.__name__)

    def add_plot_page(self, plots: list[PlotData], page_title: str):
        """
        Adds a 'page' of plots to be displayed by the navigator.

        Args:
            plots: A list of PlotData objects to display on this page.
            page_title: The title for this specific page of plots.
        """
        self._plot_pages.append({'plots': plots, 'title': page_title})

    def show_plots(self, main_title: str = "Interactive Plot Comparison"):
        """
        Launches the interactive plot window with all added pages.

        Use the left and right arrow keys to navigate between pages.
        """
        if not self._plot_pages:
            self._logger.debug("No plot pages to show.")
            return

        navigator = PlotNavigator(self._plot_pages, main_title)
        navigator.show()

        self._plot_pages = []

    def prepare_stft_for_plotting(self,
                                  raw_stft_matrix: np.ndarray,
                                  title: str = "STFT Magnitude Spectrogram",
                                  cmap: str = "magma") -> PlotData:
        """
        Takes a raw STFT matrix and prepares it for plotting.

        Args:
            raw_stft_matrix (np.ndarray): The raw STFT matrix.
            title (str, optional): The title of the plot.
            cmap (str, optional): The colormap to use for the plot.

        Returns:
            A PlotData object containing the dB-scaled spectrogram
            and all necessary metadata for visualization.
        """
        magnitude = self._wave_core.compute_magnitude_spectrogram(raw_stft_matrix)
        db_spectrogram = self._wave_core.magnitudes_to_decibels(magnitude)

        return PlotData(
            data=db_spectrogram,
            title=title,
            xlabel="Time (Frames)",
            ylabel="Frequency (Bins)",
            colorbar_label="Magnitude (dB)",
            cmap=cmap,
        )

    def prepare_filtered_spectrogram_for_plotting(
            self,
            power_spectrogram: np.ndarray,
            title: str = "Filtered Spectrogram",
            cmap: str = "magma"
    ) -> PlotData:
        """
        Takes a power spectrogram (e.g., from median filtering) and prepares it for plotting.

        Args:
            power_spectrogram (np.ndarray): The 2D array of power values.
            title (str, optional): The title of the plot.
            cmap (str, optional): The colormap to use for the plot.

        Returns:
            A PlotData object ready for the composer.
        """
        db_spectrogram = self._wave_core.power_to_decibels(power_spectrogram)

        return PlotData(
            data=db_spectrogram,
            title=title,
            xlabel="Time (Frames)",
            ylabel="Frequency (Bins)",
            colorbar_label="Power (dB)",
            cmap=cmap
        )
