from typing import Tuple, Callable

import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.blaze.blaze import Blaze


class MedianFilterCalculator:
    def __init__(self,
                 logger: HoornLogger,
                 blaze: Blaze,
                 db_to_power_func: Callable[[np.ndarray], np.ndarray],
                 ):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        self._blaze = blaze
        self._db_to_power_func = db_to_power_func

    @staticmethod
    def _validate_power_db_spectrogram(power_db_spectrogram: np.ndarray) -> None:
        if np.isnan(power_db_spectrogram).any():
            raise ValueError("Power dB Spectrogram cannot contain NaN values.")
        if not np.issubdtype(power_db_spectrogram.dtype, np.number):
            raise ValueError("Power dB Spectrogram must have numeric dtype")

    @staticmethod
    def _get_frames_per_second(audio_sample_rate: int, hop_size_samples: int) -> float:
        return audio_sample_rate / float(hop_size_samples)

    @staticmethod
    def _get_hertz_bin(audio_sample_rate: int, frame_size_samples: int) -> float:
        return audio_sample_rate / float(frame_size_samples)

    @staticmethod
    def _get_harmonic_kernel(harmonic_time_s: float, frames_per_second: float) -> int:
        return int(round(harmonic_time_s * frames_per_second))

    @staticmethod
    def _get_percussive_kernel(percussive_band_hz: float, bin_hertz: float) -> int:
        return int(round(percussive_band_hz / bin_hertz))

    def median_filter_compute_harmonic_and_percussive(
            self,
            power_db_spectrogram: np.ndarray,
            audio_sample_rate: int,
            frame_size_samples: int,
            hop_size_samples: int,
            *,
            harmonic_time_s: float = 0.75,
            percussive_band_hz: float = 400.0,
            harmonic_kernel_frames: int | None = None,
            percussive_kernel_bins: int | None = None,
            return_power: bool = True,
            num_bins: int = 4096
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._validate_power_db_spectrogram(power_db_spectrogram)

        frames_per_second = self._get_frames_per_second(audio_sample_rate, hop_size_samples)
        bin_hertz = self._get_hertz_bin(audio_sample_rate, frame_size_samples)

        kernel_harmonic = harmonic_kernel_frames or self._get_harmonic_kernel(harmonic_time_s, frames_per_second)
        kernel_percussive = percussive_kernel_bins or self._get_percussive_kernel(percussive_band_hz, bin_hertz)

        self._logger.trace(
            f"HPSS kernels -> harmonic_time: {kernel_harmonic} frames (~{kernel_harmonic/frames_per_second:.2f}s), "
            f"percussive_freq: {kernel_percussive} bins (~{kernel_percussive*bin_hertz:.0f} Hz)",
            separator=self._separator,
        )

        spec_f32 = np.ascontiguousarray(power_db_spectrogram, dtype=np.float32)

        (harmonic_f32, percussive_f32) = self._blaze.filters_rank_median_2d_both_compute(
            spec_f32, horizontal_window_length=kernel_harmonic, vertical_window_length=kernel_percussive, number_of_bins=num_bins
        )

        dtype_out = power_db_spectrogram.dtype
        harmonic_filter = harmonic_f32.astype(dtype_out, copy=False)
        percussive_filter = percussive_f32.astype(dtype_out, copy=False)

        if return_power:
            harmonic_power = self._db_to_power_func(harmonic_filter)
            percussive_power = self._db_to_power_func(percussive_filter)
            return harmonic_power, percussive_power

        return harmonic_filter, percussive_filter

    def median_filter_compute_horizontal(
            self,
            power_db_spectrogram: np.ndarray,
            audio_sample_rate: int,
            hop_size_samples: int,
            *,
            harmonic_time_s: float = 0.75,
            harmonic_kernel_frames: int | None = None,
            return_power: bool = True,
            num_bins: int = 4096
    ) -> np.ndarray:
        self._validate_power_db_spectrogram(power_db_spectrogram)

        frames_per_second = self._get_frames_per_second(audio_sample_rate, hop_size_samples)
        kernel_harmonic = harmonic_kernel_frames or self._get_harmonic_kernel(harmonic_time_s, frames_per_second)

        self._logger.debug(
            f"HPSS kernels -> harmonic_time: {kernel_harmonic} frames (~{kernel_harmonic/frames_per_second:.2f}s)",
            separator=self._separator,
        )

        spec_f32 = np.ascontiguousarray(power_db_spectrogram, dtype=np.float32)

        harmonic_f32 = self._blaze.filters_rank_median_2d_horizontal_compute(
            spec_f32, kernel_harmonic, num_bins
        )

        dtype_out = power_db_spectrogram.dtype
        harmonic_db = harmonic_f32.astype(dtype_out, copy=False)

        if return_power:
            harmonic_power = self._db_to_power_func(harmonic_db)
            return harmonic_power

        return harmonic_db

    def median_filter_compute_vertical(
            self,
            power_db_spectrogram: np.ndarray,
            audio_sample_rate: int,
            frame_size_samples: int,
            *,
            percussive_band_hz: float = 400.0,
            percussive_kernel_bins: int | None = None,
            return_power: bool = True,
            num_bins: int = 4096
    ) -> np.ndarray:
        self._validate_power_db_spectrogram(power_db_spectrogram)

        bin_hertz = self._get_hertz_bin(audio_sample_rate, frame_size_samples)
        kernel_percussive = percussive_kernel_bins or self._get_percussive_kernel(percussive_band_hz, bin_hertz)

        self._logger.debug(
            f"HPSS kernels -> percussive_freq: {kernel_percussive} bins (~{kernel_percussive*bin_hertz:.0f} Hz)",
            separator=self._separator,
        )

        spec_f32 = np.ascontiguousarray(power_db_spectrogram, dtype=np.float32)
        percussive_f32 = self._blaze.filters_rank_median_2d_vertical_compute(spec_f32, kernel_percussive, num_bins)

        dtype_out = power_db_spectrogram.dtype
        percussive_db = percussive_f32.astype(dtype_out, copy=False)

        if return_power:
            return self._db_to_power_func(percussive_db)

        return percussive_db
