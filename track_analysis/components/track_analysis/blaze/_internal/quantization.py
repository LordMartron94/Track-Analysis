from typing import List

import numba
import numpy as np

from track_analysis.components.track_analysis.blaze._internal.profiling.config import blaze_kernel


@blaze_kernel(cache=True, fastmath=True, inline="always")
def quantization_scale_compute(number_of_bins: int, minimum_value: float, maximum_value: float) -> float:
    return (number_of_bins - 1) / (maximum_value - minimum_value)

# noinspection t
@blaze_kernel(parallel=True, cache=True, fastmath=True, inline="always")
def arrays_quantize(
        minimum_value: float,
        number_of_rows: int,
        number_of_columns: int,
        scale_factor: float,
        number_of_bins: int,
        input_arrays: List[np.ndarray],
) -> List[np.ndarray]:
    max_index = np.int32(number_of_bins - 1)
    n_arrays = len(input_arrays)

    # allocate outputs (same shapes, uint16 indices)
    outputs = [np.empty((number_of_rows, number_of_columns), dtype=np.uint16) for _ in range(n_arrays)]

    for i in numba.prange(number_of_rows):
        for j in range(number_of_columns):
            for a in range(n_arrays):
                # scale and clamp
                scaled = (input_arrays[a][i, j] - minimum_value) * scale_factor
                idx = int(scaled)
                if idx < 0:
                    idx = 0
                elif idx > max_index:
                    idx = max_index

                outputs[a][i, j] = np.uint16(idx)

    return outputs

@blaze_kernel(parallel=True, cache=True, fastmath=True, inline="always")
def arrays_dequantize(
        minimum_value: float,
        number_of_rows: int,
        number_of_columns: int,
        scale_factor: float,
        quantized_arrays: List[np.ndarray]
) -> List[np.ndarray]:
    inverse_scale = 1.0 / scale_factor
    outputs: List[np.ndarray] = [np.empty((number_of_rows, number_of_columns), dtype=np.float32) for _ in quantized_arrays]

    for i in numba.prange(number_of_rows):
        for j in range(number_of_columns):
            for arr_idx in range(len(quantized_arrays)):
                outputs[arr_idx][i, j] = quantized_arrays[arr_idx][i, j] * inverse_scale + minimum_value

    return outputs
