from typing import Tuple

import numba
import numpy as np

from track_analysis.components.track_analysis.blaze._internal.profiling.config import blaze_kernel


@blaze_kernel(inline='always', fastmath=True)
def array_1d_zero_out(array: np.ndarray) -> None:
    array[:] = 0

# noinspection t
@blaze_kernel(parallel=True, cache=True, fastmath=True, inline="always")
def array_2d_min_max_find(values: np.ndarray) -> Tuple[float, float]:
    number_of_rows = values.shape[0]
    number_of_columns = values.shape[1]

    partial_minima = np.empty(number_of_rows, dtype=values.dtype)
    partial_maxima = np.empty(number_of_rows, dtype=values.dtype)

    # Row-wise min/max
    for row_index in numba.prange(number_of_rows):
        first_value = values[row_index, 0]
        row_min = first_value
        row_max = first_value

        for col_index in range(1, number_of_columns):
            current_value = values[row_index, col_index]
            if current_value < row_min:
                row_min = current_value
            elif current_value > row_max:
                row_max = current_value

        partial_minima[row_index] = row_min
        partial_maxima[row_index] = row_max

    # Global min/max
    min_value = partial_minima[0]
    max_value = partial_maxima[0]

    for row_index in range(1, number_of_rows):
        if partial_minima[row_index] < min_value:
            min_value = partial_minima[row_index]
        if partial_maxima[row_index] > max_value:
            max_value = partial_maxima[row_index]

    return min_value, max_value
