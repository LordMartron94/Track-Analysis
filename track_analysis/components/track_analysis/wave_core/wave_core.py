from pathlib import Path
from typing import Tuple

import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_core.audio_reader import AudioReader


class WaveCore:
    """
    High-Level API for dealing with audio-processing.

    You can expect the highest possible performance for the provided methods, as every method is meticulously benchmarked and compared.
    All to provide the best speed as is possible within Python's limits.
    """
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._reader = AudioReader()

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
