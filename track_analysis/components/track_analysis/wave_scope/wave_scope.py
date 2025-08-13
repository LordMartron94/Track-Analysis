import math

import numpy as np
import matplotlib.pyplot as plt

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.components.track_analysis.wave_scope.model.plot_data import PlotData


class WaveScope:
    """High-Level API for visualizing audio."""
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        self._wave_core: WaveCore = WaveCore(logger)

        self._logger.trace("Successfully initialized.", separator=self._separator)

    def plot_composer(self,
                      plots: list[PlotData],
                      main_title: str = "Data Comparison") -> None:
        """
        Arranges and plots any number of PlotData objects in a single figure.

        This function is generic and relies on the provided PlotData objects
        for all plot-specific information, including data, titles, and labels.

        Args:
            plots: List of PlotData objects
            main_title: The title for the window.
        """
        n_plots = len(plots)
        if n_plots == 0:
            print("No plots to display.")
            return

        n_cols = int(math.ceil(math.sqrt(n_plots)))
        n_rows = int(math.ceil(n_plots / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        fig.suptitle(main_title, fontsize=16)

        axes = np.atleast_1d(axes).flatten()

        for i, plot in enumerate(plots):
            ax = axes[i]

            img = ax.imshow(plot.data, aspect='auto', origin='lower', cmap=plot.cmap)
            ax.set_title(plot.title)
            ax.set_xlabel(plot.xlabel)
            ax.set_ylabel(plot.ylabel)

            # Add the colorbar
            cbar = fig.colorbar(img, ax=ax)
            cbar.set_label(plot.colorbar_label)

        # Hide any unused subplots
        for i in range(n_plots, len(axes)):
            axes[i].axis('off')

        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        plt.show()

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
        magnitude = self._wave_core.compute_magnitudes(raw_stft_matrix)
        db_spectrogram = self._wave_core.magnitudes_to_decibels(magnitude)

        return PlotData(
            data=db_spectrogram,
            title=title,
            xlabel="Time (Frames)",
            ylabel="Frequency (Bins)",
            colorbar_label="Magnitude (dB)",
            cmap=cmap,
        )
