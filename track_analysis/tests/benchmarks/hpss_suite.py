from typing import List, Callable, Tuple

import librosa.effects
import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.tests.benchmarks.benchmark_suite_interface import IBenchmarkSuite
from track_analysis.tests.constants import LOGGER, TEST_PATH


class HPSSBenchmarkSuite(IBenchmarkSuite):
    def __init__(self, logger: HoornLogger):
        super().__init__(logger)
        self._separator: str = self.__class__.__name__
        self._wave_core: WaveCore = WaveCore(logger)

    @staticmethod
    def _ensure_min3_then_odd(v: int) -> int:
        v = v if v >= 3 else 3
        return v if (v % 2 == 1) else (v + 1)

    def prepare(self) -> None:
        # 1) shared input
        self._audio, self._sample_rate = self._wave_core.file_read(
            TEST_PATH, output_sample_rate=22050, convert_to_mono=True, output_dtype=np.float32
        )

        # 2) STFT geometry = your pipeline defaults
        stft_frame_size_ms = 93
        stft_overlap_factor = 0.25
        self._frame_size_samples = int(round(self._sample_rate * stft_frame_size_ms / 1000.0))
        self._hop_length = int(round(self._frame_size_samples * (1.0 - stft_overlap_factor)))
        self._n_fft = self._frame_size_samples
        self._win_length = self._frame_size_samples

        # 3) Kernel sizes using your formulas
        frames_per_second = self._sample_rate / float(self._hop_length)
        hertz_per_bin = self._sample_rate / float(self._frame_size_samples)

        median_filter_harmonic_time_s = 0.75
        median_filter_percussive_band_hz = 400.0

        harmonic_kernel_frames_raw = int(round(median_filter_harmonic_time_s * frames_per_second))
        percussive_kernel_bins_raw = int(round(median_filter_percussive_band_hz / hertz_per_bin))

        self._harmonic_kernel_frames = self._ensure_min3_then_odd(harmonic_kernel_frames_raw)
        self._percussive_kernel_bins = self._ensure_min3_then_odd(percussive_kernel_bins_raw)

        # 4) Pack librosa kwargs
        self._librosa_kwargs = dict(
            kernel_size=(self._harmonic_kernel_frames, self._percussive_kernel_bins),
            power=2.0,
            mask=False,
            margin=(1.0, 6.0),
            n_fft=self._n_fft,
            hop_length=self._hop_length,
            win_length=self._win_length,
            window="hann",
            center=True,
            pad_mode="reflect",
        )

        # 5) Precompute our STFT for HPSS-only comparison
        self._our_spectrogram, _, _ = self._wave_core.stft_compute(
            self._audio, self._sample_rate,
            overlap_factor=stft_overlap_factor,
            frame_size_ms=stft_frame_size_ms,
            window_func=np.hanning,
        )

    @property
    def benchmark_settings(self) -> Tuple[int, int]:
        return 10, 1

    @property
    def benchmark_suite_name(self) -> str:
        return "Harmonic-Percussive Source Separation"

    def get_methods(self) -> List[Callable]:
        return [
            self._own_hpss,
            self._librosa_effects_hpss,
            self._librosa_decompose_on_our_stft,
        ]

    def _own_hpss(self):
        self._wave_core.hpss_decompose_pipeline(
            audio=self._audio,
            output_sample_rate=self._sample_rate,
            stft_overlap_factor=0.25,
            stft_frame_size_ms=93,
            stft_window_func=np.hanning,
            power_compute_exponent=2.0,
            power_to_db_db_ref=np.max,
            median_filter_harmonic_time_s=0.75,
            median_filter_percussive_band_hz=400.0,
            median_filter_num_bins=4096,
            harmonic_mask_margin=1.0,
            percussive_mask_margin=6.0,
        )

    def _librosa_effects_hpss(self):
        librosa.effects.hpss(self._audio, **self._librosa_kwargs)

    def _librosa_decompose_on_our_stft(self):
        librosa.decompose.hpss(
            self._our_spectrogram,
            kernel_size=(self._harmonic_kernel_frames, self._percussive_kernel_bins),
            power=2.0,
            mask=False,
            margin=(1.0, 6.0),
        )

if __name__ == "__main__":
    logger = LOGGER
