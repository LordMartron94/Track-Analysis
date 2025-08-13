from pathlib import Path
from typing import Tuple, Callable

import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_core.audio_reader import AudioReader
from track_analysis.components.track_analysis.wave_core.stft_calculator import STFTCalculator


class WaveCore:
    """
    High-Level API for dealing with audio-processing.

    You can expect the highest possible performance for the provided methods, as every method is meticulously benchmarked and compared.
    All to provide the best speed as is possible within Python's limits.
    """
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._reader = AudioReader()
        self._stft_calculator = STFTCalculator(logger)

    def read_file(self,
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
            The sample array is in the shape (samples, channels).
        """
        return self._reader.read_file(audio_path, output_sample_rate, convert_to_mono, output_dtype)

    def compute_stft_matrix(
            self,
            raw_audio: np.ndarray,
            sample_rate: int,
            overlap_factor: float = 0.25,
            frame_size_ms: int = 93,
            window_func: Callable[[bool | int | float ], np.ndarray] = np.hanning,
    ) -> np.ndarray:
        """
        Computes the Short-Time Fourier Transform (STFT) of an audio signal.

        Args:
            raw_audio (np.ndarray): The input audio signal.
            sample_rate (int): The sample rate of the audio.
            overlap_factor: The amount of overlap between frames.
            frame_size_ms (int): The desired frame size in milliseconds.
            window_func: The window function to apply.

        Returns:
            np.ndarray: The complex-valued STFT matrix with shape (frequencies, frames).
        """
        return self._stft_calculator.compute_stft_matrix(
            raw_audio,
            sample_rate,
            overlap_factor,
            frame_size_ms,
            window_func,
        )

    @staticmethod
    def compute_magnitudes(stft_matrix: np.ndarray) -> np.ndarray:
        """
        Computes the magnitudes of the stft matrix by a simple absolute value function.

        Args:
            stft_matrix: The stft matrix to compute magnitudes from.

        Returns:
            The magnitudes of the stft matrix.
        """
        return np.abs(stft_matrix)

    @staticmethod
    def magnitudes_to_decibels(magnitude_stft: np.ndarray) -> np.ndarray:
        """
        Transforms the raw magnitude stft to decibels using a standard logarithmic function.

        Args:
            magnitude_stft: The raw magnitude stft to be transformed.

        Returns:
            The transformed magnitude stft.
        """
        epsilon = 1e-6
        magnitude_stft_adjusted = magnitude_stft + epsilon

        return 20 * np.log10(magnitude_stft_adjusted)

