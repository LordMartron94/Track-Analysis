from math import ceil
from typing import List, Callable, Tuple

import numba
import numpy as np
import scipy
from scipy.ndimage import median_filter
from skimage.filters import median
from skimage.morphology import footprint_rectangle

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.components.track_analysis.wave_scope.wave_scope import WaveScope
from track_analysis.tests.benchmarks.benchmark_suite_interface import IBenchmarkSuite
from track_analysis.tests.constants import TEST_PATH, LOGGER


@numba.jit(nopython=True, parallel=True)
def manual_vertical_median_filter(spectrogram, filter_size) -> np.ndarray:
    output = np.zeros_like(spectrogram)
    half_size = filter_size // 2

    for col in numba.prange(spectrogram.shape[1]):
        for row in range(spectrogram.shape[0]):
            start = max(0, row - half_size)
            end = min(spectrogram.shape[0], row + half_size + 1)

            neighborhood = spectrogram[start:end, col]
            output[row, col] = np.median(neighborhood)

    return output

@numba.jit(nopython=True, parallel=True)
def manual_horizontal_median_filter(spectrogram, filter_size) -> np.ndarray:
    output = np.zeros_like(spectrogram)
    half_size = filter_size // 2

    for row in numba.prange(spectrogram.shape[0]):
        for col in range(spectrogram.shape[1]):
            start = max(0, col - half_size)
            end = min(spectrogram.shape[1], col + half_size + 1)

            neighborhood = spectrogram[row, start:end]
            output[row, col] = np.median(neighborhood)

    return output


class MedianFilteringSuite(IBenchmarkSuite):
    def __init__(self, logger: HoornLogger):
        super().__init__(logger)

        wave_core: WaveCore = WaveCore(logger)
        self._wave_core = wave_core

        audio_path = TEST_PATH
        raw_audio, sample_rate = wave_core.read_file(audio_path)

        self._audio_sr = sample_rate

        stft_matrix, used_frame_size, used_hop_size = wave_core.compute_stft_matrix(raw_audio, sample_rate)

        self._used_hop_size = used_hop_size

        magnitude_spectrogram = wave_core.compute_magnitude_spectrogram(stft_matrix)
        self._power_spectrogram = wave_core.compute_power_spectrogram(magnitude_spectrogram)

        if np.nan in self._power_spectrogram:
            raise ValueError("Power Spectrogram contains NaNs")

        filter_duration_seconds = 0.2

        self._filter_size = ceil((self._audio_sr / self._used_hop_size) * filter_duration_seconds)
        self._logger.debug(f"DETERMINED FILTER SIZE: {self._filter_size} - configuration: [target seconds={filter_duration_seconds}, audio_sr={self._audio_sr}, hop_size={self._used_hop_size}]")

    @property
    def benchmark_settings(self) -> Tuple[int, int]:
        return 10, 2

    @property
    def benchmark_suite_name(self) -> str:
        return "Median Filtering V6"

    def get_methods(self) -> List[Callable]:
        return [
            self._scipy_median_filter,
            # self._scipy_median_filter_2d,
            # self._manual_median_filter,
            self._manual_median_filter_optimized
        ]

    def _scipy_median_filter(self) -> Tuple[np.ndarray, np.ndarray]:
        harmonic_filter = median_filter(
            input=self._power_spectrogram,
            size=(self._filter_size, 1)
        )

        percussive_filter = median_filter(
            input=self._power_spectrogram,
            size=(1, self._filter_size)
        )

        return harmonic_filter, percussive_filter

    def _scipy_median_filter_2d(self) -> Tuple[np.ndarray, np.ndarray]:
        harmonic_filter = scipy.signal.medfilt2d(
            self._power_spectrogram,
            kernel_size=(self._filter_size, 1)
        )

        # For the percussive filter
        percussive_filter = scipy.signal.medfilt2d(
            self._power_spectrogram,
            kernel_size=(1, self._filter_size)
        )

        return harmonic_filter, percussive_filter

    def _scikit_median_filter(self) -> Tuple[np.ndarray, np.ndarray]:
        harmonic_footprint = footprint_rectangle((self._filter_size, 1))
        harmonic_filter = median(self._power_spectrogram, footprint=harmonic_footprint)

        percussive_footprint = footprint_rectangle((1, self._filter_size))
        percussive_filter = median(self._power_spectrogram, footprint=percussive_footprint)

        return harmonic_filter, percussive_filter

    def _manual_median_filter(self) -> Tuple[np.ndarray, np.ndarray]:
        harmonic_filter = manual_horizontal_median_filter(self._power_spectrogram, self._filter_size)
        percussive_filter = manual_vertical_median_filter(self._power_spectrogram, self._filter_size)

        return harmonic_filter, percussive_filter

    def _manual_median_filter_optimized(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._wave_core.compute_median_filters(
            self._power_spectrogram,
            self._audio_sr,
            self._used_hop_size,
        )


if __name__ == "__main__":
    # --- Setup and Data Generation (no changes here) ---
    visualizer: WaveScope = WaveScope(LOGGER)
    suite = MedianFilteringSuite(LOGGER)

    # Run all filtering methods
    harmonic_filter, percussive_filter = suite._manual_median_filter()
    harmonic_filter_optimized, percussive_filter_optimized = suite._manual_median_filter_optimized()

    # --- Prepare all PlotData objects (no changes here) ---
    original_plot = visualizer.prepare_filtered_spectrogram_for_plotting(
        suite._power_spectrogram,
        title="Original Power Spectrogram"
    )
    # Prepare plots for scipy.ndimage
    harmonic_plot = visualizer.prepare_filtered_spectrogram_for_plotting(harmonic_filter, title="Harmonic (regular)")
    percussive_plot = visualizer.prepare_filtered_spectrogram_for_plotting(percussive_filter, title="Percussive (regular)")

    harmonic_plot_v2 = visualizer.prepare_filtered_spectrogram_for_plotting(harmonic_filter, title="Harmonic (optimized)")
    percussive_plot_v2 = visualizer.prepare_filtered_spectrogram_for_plotting(percussive_filter, title="Percussive (optimized)")

    # --- Group plots by method and add them as navigable pages ---

    # Page 1: SciPy (ndimage) Comparison
    visualizer.add_plot_page(
        plots=[original_plot, harmonic_plot, percussive_plot],
        page_title="Page 1/2: regular"
    )

    # Page 2: SciPy (signal) Comparison
    visualizer.add_plot_page(
        plots=[original_plot, harmonic_plot_v2, percussive_plot_v2],
        page_title="Page 2/2: optimized"
    )

    # --- Launch the interactive navigator ---
    visualizer.show_plots(main_title="Median Filter Implementation Comparison")
