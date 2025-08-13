from math import ceil
from typing import Tuple

import numba
import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger


# noinspection t
@numba.jit(nopython=True, inline='always')
def sliding_median_1d(arr, filter_size):
    n = len(arr)
    output = np.zeros_like(arr)
    if n == 0:
        return output
    # Explicitly cast filter_size to int64 to ensure valid shape for np.zeros
    filter_size = numba.int64(min(filter_size, n))
    half_size = filter_size // 2
    pad_value = arr[0] if n > 0 else 0.0

    if n < filter_size:
        window = arr.copy()
        window.sort()
        median = (window[len(window) // 2 - 1] + window[len(window) // 2]) / 2 if len(window) % 2 == 0 else window[len(window) // 2]
        output[:] = median
        return output

    window = np.zeros(filter_size, dtype=arr.dtype)
    window[:filter_size] = arr[:filter_size]
    window.sort()
    output[half_size] = (window[filter_size // 2 - 1] + window[filter_size // 2]) / 2 if filter_size % 2 == 0 else window[filter_size // 2]

    for i in range(half_size + 1, n - half_size):
        old_val = arr[i - half_size - 1]
        idx = np.searchsorted(window, old_val)
        if idx < filter_size:
            window[idx:filter_size-1] = window[idx+1:filter_size]
            window[filter_size-1] = pad_value
        new_val = arr[i + half_size]
        idx = np.searchsorted(window[:filter_size-1], new_val)
        if idx < filter_size - 1:
            window[idx+1:filter_size] = window[idx:filter_size-1]
            window[idx] = new_val
        else:
            window[filter_size-1] = new_val
        output[i] = (window[filter_size // 2 - 1] + window[filter_size // 2]) / 2 if filter_size % 2 == 0 else window[filter_size // 2]

    for k in range(half_size):
        if k < n:
            output[k] = 0.0
        if n - 1 - k < n:
            output[n - 1 - k] = 0.0
    return output

@numba.jit(nopython=True, parallel=True)
def horizontal_median_filter(spectrogram, filter_size):
    rows, cols = spectrogram.shape
    output = np.zeros_like(spectrogram)
    if rows == 0 or cols == 0:
        return output

    filter_size = numba.int64(filter_size)
    for row in numba.prange(rows):
        output[row, :] = sliding_median_1d(spectrogram[row, :], filter_size)
    return output

@numba.jit(nopython=True, parallel=True)
def vertical_median_filter(spectrogram, filter_size):
    rows, cols = spectrogram.shape
    output = np.zeros_like(spectrogram)
    if rows == 0 or cols == 0:
        return output

    filter_size = numba.int64(filter_size)
    for col in numba.prange(cols):
        output[:, col] = sliding_median_1d(spectrogram[:, col], filter_size)
    return output


class MedianFilterCalculator:
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._separator: str = self.__class__.__name__

    def compute_median_filters(
            self,
            power_spectrogram: np.ndarray,
            audio_sample_rate: int,
            power_spectrogram_hop_size_frames: int,
            filter_duration_seconds: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray]:
        if np.nan in power_spectrogram:
            raise ValueError("Power Spectrogram cannot contain NaN values.")

        if not np.issubdtype(power_spectrogram.dtype, np.number):
            raise ValueError("Spectrogram must have numeric dtype")

        filter_size = ceil((audio_sample_rate / power_spectrogram_hop_size_frames) * filter_duration_seconds)
        self._logger.debug(f"DETERMINED FILTER SIZE: {filter_size} - configuration: [target seconds={filter_duration_seconds}, audio_sr={audio_sample_rate}, hop_size={power_spectrogram_hop_size_frames}]", separator=self._separator)

        harmonic_filter = horizontal_median_filter(power_spectrogram, filter_size)
        percussive_filter = vertical_median_filter(power_spectrogram, filter_size)

        return harmonic_filter, percussive_filter
