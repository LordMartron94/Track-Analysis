from math import ceil
from typing import List, Callable, Tuple

import numpy as np
from scipy.ndimage import median_filter

from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.components.track_analysis.wave_scope.wave_scope import WaveScope
from track_analysis.tests.benchmarks.benchmark_suite_interface import IBenchmarkSuite
from track_analysis.tests.constants import TEST_PATH, LOGGER


class MedianFilteringSuite(IBenchmarkSuite):
    def prepare(self) -> None:
        wave_core: WaveCore = WaveCore(self._logger)
        self._wave_core = wave_core

        audio_path = TEST_PATH
        raw_audio, sample_rate = wave_core.file_read(audio_path)
        self._audio_sr = sample_rate

        stft_matrix, used_frame_size, used_hop_size = wave_core.stft_compute(raw_audio, sample_rate)
        self._used_frame_size = used_frame_size
        self._used_hop_size = used_hop_size

        # Power (non-negative), then dB for WaveCore/refs
        magnitude_spectrogram = wave_core.spectrogram_magnitude_compute(stft_matrix)
        self._power_spectrogram = wave_core.spectrogram_magnitude_to_power_convert(magnitude_spectrogram)
        if np.isnan(self._power_spectrogram).any():
            raise ValueError("Power Spectrogram contains NaNs")

        # dB reference for filtering
        self._power_db = wave_core.power_to_db_convert(np.maximum(1e-12, self._power_spectrogram))

        filter_duration_seconds = 0.2
        self._filter_size = ceil((self._audio_sr / self._used_hop_size) * filter_duration_seconds)
        self._logger.debug(
            f"DETERMINED FILTER SIZE: {self._filter_size} - configuration: "
            f"[target seconds={filter_duration_seconds}, audio_sr={self._audio_sr}, hop_size={self._used_hop_size}]"
        )

    @property
    def benchmark_settings(self) -> Tuple[int, int]:
        return 10, 2

    @property
    def benchmark_suite_name(self) -> str:
        return "Median Filtering V10"

    def get_methods(self) -> List[Callable]:
        return [
            self._scipy_median_filter,
            self._manual_median_filter_optimized
        ]

    def _scipy_median_filter(self) -> Tuple[np.ndarray, np.ndarray]:
        harmonic_db = median_filter(self._power_db, size=(1, self._filter_size), mode="reflect")
        percussive_db = median_filter(self._power_db, size=(self._filter_size, 1), mode="reflect")
        return harmonic_db, percussive_db

    def _manual_median_filter_optimized(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._wave_core.median_filter_compute_harmonic_and_percussive(
            power_db_spectrogram=self._power_db,
            audio_sample_rate=self._audio_sr,
            frame_size_samples=self._used_frame_size,
            hop_size_samples=self._used_hop_size,
            harmonic_kernel_frames=self._filter_size,
            percussive_kernel_bins=self._filter_size,
            return_power=False,
            num_bins=4096,
        )


if __name__ == "__main__":
    visualizer: WaveScope = WaveScope(LOGGER)
    suite = MedianFilteringSuite(LOGGER)
    suite.prepare()

    # Baseline (SciPy) in dB
    harm_ref_db, perc_ref_db = suite._scipy_median_filter()
    # Optimized (WaveCore) in dB
    harm_wc_db, perc_wc_db   = suite._manual_median_filter_optimized()

    # Show original in dB for consistency
    original_plot = visualizer.filtered_power_db_spectrogram_plot_prepare(
        suite._power_db, title="Original dB Spectrogram"
    )

    # Page 1: SciPy (baseline)
    harm_plot_ref = visualizer.filtered_power_db_spectrogram_plot_prepare(harm_ref_db, "Harmonic (SciPy dB)")
    perc_plot_ref = visualizer.filtered_power_db_spectrogram_plot_prepare(perc_ref_db, "Percussive (SciPy dB)")
    visualizer.plot_page_add(
        plots=[original_plot, harm_plot_ref, perc_plot_ref],
        page_title="Page 1/2: SciPy baseline (dB)"
    )

    # Page 2: WaveCore (optimized)
    harm_plot_wc  = visualizer.filtered_power_db_spectrogram_plot_prepare(harm_wc_db, "Harmonic (WaveCore dB)")
    perc_plot_wc  = visualizer.filtered_power_db_spectrogram_plot_prepare(perc_wc_db, "Percussive (WaveCore dB)")
    visualizer.plot_page_add(
        plots=[original_plot, harm_plot_wc, perc_plot_wc],
        page_title="Page 2/2: WaveCore optimized (dB)"
    )

    # visualizer.plot_pages_show(main_title="Median Filter Implementation Comparison (dB domain)")
