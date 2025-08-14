from pathlib import Path
from typing import Tuple, Callable

import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_core._internal.audio_reader import AudioReader
from track_analysis.components.track_analysis.wave_core._internal.median_filter_calculator import MedianFilterCalculator
from track_analysis.components.track_analysis.wave_core._internal.stft_calculator import STFTCalculator


class WaveCore:
    """
    High-Level API for dealing with audio-processing.

    You can expect the highest possible performance for the provided methods, as every method is meticulously benchmarked and compared.
    All to provide the best speed as is possible within Python's limits.

    For some features (i.e., the median filter), an extremely fast manual implementation using pure numpy and numba have been made.
    """
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._reader = AudioReader()
        self._stft_calculator = STFTCalculator(logger)
        self._median_filter_calculator = MedianFilterCalculator(logger)

    def file_read(self,
                  audio_path: Path,
                  output_sample_rate: int | None = 22050,
                  convert_to_mono: bool = True,
                  output_dtype: np.dtype = np.float32) -> Tuple[np.ndarray, int]:
        """
        Reads a file from a path.

        Args:
            audio_path: Path to the audio file.
            output_sample_rate: Sample rate of the output file. If set to None, will use the audio's original sampling rate.
            convert_to_mono: Whether to convert the audio file to mono.
            output_dtype: Data type of the output sample array.

        Returns:
            A tuple consisting of the samples in the specified format and the sample rate of the output.
            The sample array is in the shape (samples, channels) for multichannel audio. For mono it is (samples,).
        """
        return self._reader.file_read(audio_path, output_sample_rate, convert_to_mono, output_dtype)

    def stft_compute(
            self,
            raw_audio: np.ndarray,
            sample_rate: int,
            overlap_factor: float = 0.25,
            frame_size_ms: int = 93,
            window_func: Callable[[bool | int | float ], np.ndarray] = np.hanning,
    ) -> Tuple[np.ndarray, int, int]:
        """
        Computes the Short-Time Fourier Transform (STFT) of an audio signal.

        Args:
            raw_audio (np.ndarray): The input audio signal.
            sample_rate (int): The sample rate of the audio.
            overlap_factor: The amount of overlap between frames.
            frame_size_ms (int): The desired frame size in milliseconds.
            window_func: The window function to apply.

        Returns:
            Item 1: The complex-valued STFT matrix with shape (frequencies, frames).
            Item 2: The frame size (samples) used in the STFT.
            Item 3: The hop size (samples) used in the STFT.
        """
        return self._stft_calculator.stft_compute(
            raw_audio,
            sample_rate,
            overlap_factor,
            frame_size_ms,
            window_func,
        )

    def median_filter_compute(
            self,
            power_spectrogram: np.ndarray,
            audio_sample_rate: int,
            power_spectrogram_hop_size_frames: int,
            filter_duration_seconds: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes harmonic and percussive median filters on a power spectrogram.

        Args:
            power_spectrogram (np.ndarray): The power spectrogram.
            audio_sample_rate (int): The sample rate of the audio.
            power_spectrogram_hop_size_frames (int): The hop size of the power spectrogram.
            filter_duration_seconds (float): The desired duration of the filter.

        Returns:
            The harmonic and percussive median filters respectively (harmonic, percussive).
        """
        return self._median_filter_calculator.median_filter_compute(
            power_spectrogram,
            audio_sample_rate,
            power_spectrogram_hop_size_frames,
            filter_duration_seconds,
        )

    @staticmethod
    def spectrogram_magnitude_compute(stft_matrix: np.ndarray) -> np.ndarray:
        """
        Computes the magnitudes of the stft matrix by a simple absolute value function.

        Args:
            stft_matrix: The stft matrix to compute magnitudes from.

        Returns:
            The magnitudes of the stft matrix.
        """
        return np.abs(stft_matrix)

    @staticmethod
    def spectrogram_power_convert(magnitudes_stft: np.ndarray) -> np.ndarray:
        """
        Converts the magnitude spectrogram to a power spectrogram.

        Args:
            magnitudes_stft: The stft matrix to compute the squared magnitudes from.

        Returns:
            The squared magnitudes of the stft matrix.
        """

        return np.square(magnitudes_stft)

    @staticmethod
    def magnitudes_to_db_convert(magnitude_stft: np.ndarray, ref: float | Callable = np.max) -> np.ndarray:
        """
        Transforms the raw magnitude stft to decibels using a standard logarithmic function.

        Args:
            magnitude_stft: The raw magnitude stft to be transformed.
            ref: An optional reference for the 0db value. Can be a function (like np.max) or a float.

        Returns:
            The transformed magnitude stft in decibels.
        """
        if callable(ref):
            ref_value = ref(magnitude_stft)
        else:
            ref_value = np.abs(ref)

        epsilon = 1e-6
        log_spec = np.log10(np.maximum(epsilon, magnitude_stft) / np.maximum(epsilon, ref_value))

        return 20.0 * log_spec

    @staticmethod
    def power_to_db_convert(power_stft: np.ndarray, ref: float | Callable = np.max) -> np.ndarray:
        """
        Transforms the power stft to decibels using a standard logarithmic function.

        Args:
            power_stft: The power stft to be transformed.
            ref: An optional reference for the 0db value. Can be a function (like np.max) or a float.

        Returns:
            The transformed power stft in decibels.
        """
        if callable(ref):
            ref_value = ref(power_stft)
        else:
            ref_value = np.abs(ref)

        epsilon = 1e-6
        log_spec = np.log10(np.maximum(epsilon, power_stft) / np.maximum(epsilon, ref_value))

        return 10.0 * log_spec

