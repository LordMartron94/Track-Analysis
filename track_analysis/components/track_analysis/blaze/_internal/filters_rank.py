from typing import Tuple

import numba
import numpy as np

from track_analysis.components.track_analysis.blaze._internal.basic import value_ensure_odd_increment_if_even
from track_analysis.components.track_analysis.blaze._internal.collections_arrays import array_1d_zero_out, \
    array_2d_min_max_find
from track_analysis.components.track_analysis.blaze._internal.data_structures_fenwick_tree import fenwick_tree_update, \
    fenwick_tree_select_index_by_prefix_sum
from track_analysis.components.track_analysis.blaze._internal.data_structures_index_tables import \
    reflection_index_lookup_table_build
from track_analysis.components.track_analysis.blaze._internal.profiling.config import blaze_kernel
from track_analysis.components.track_analysis.blaze._internal.quantization import quantization_scale_compute, \
    arrays_quantize, arrays_dequantize


@blaze_kernel(cache=True, fastmath=True)
def quantization_bins_validate(num_bins: int):
    if num_bins < 2 or num_bins > 65536:
        raise ValueError("num_bins must be in [2, 65536] for uint16 quantization")


@blaze_kernel(cache=True, fastmath=True)
def median_filter_1d_apply_fenwick_quantized(
        quantized_values: np.ndarray[int],
        reflection_index_lookup: np.ndarray[int],
        window_length: int,
        fenwick_tree: np.ndarray[int],
        output_quantized_values: np.ndarray[int],
) -> None:
    n = quantized_values.shape[0]
    if n == 0:
        return

    median_rank = (window_length // 2) + 1
    array_1d_zero_out(fenwick_tree)

    # Initialize first window
    for t in range(window_length):
        v = quantized_values[reflection_index_lookup[t]]
        fenwick_tree_update(fenwick_tree, v, 1)

    output_quantized_values[0] = fenwick_tree_select_index_by_prefix_sum(
        fenwick_tree, median_rank
    )

    # Slide window center from 1..n-1
    for center in range(1, n):
        old_v = quantized_values[reflection_index_lookup[center - 1]]
        new_v = quantized_values[reflection_index_lookup[center - 1 + window_length]]
        if old_v != new_v:
            fenwick_tree_update(fenwick_tree, old_v, -1)
            fenwick_tree_update(fenwick_tree, new_v, 1)
        else:
            # no tree change -> median unchanged
            output_quantized_values[center] = output_quantized_values[center - 1]
            continue

        output_quantized_values[center] = fenwick_tree_select_index_by_prefix_sum(
            fenwick_tree, median_rank
        )


# noinspection t
@blaze_kernel(parallel=True, fastmath=True, cache=True, inline="always", debug=True)
def median_filter_2d_horizontal_pass_fenwick_quantized(
        quantized_input: np.ndarray[int],
        window_length: int,
        number_of_bins: int,
        number_of_rows: int,
        reflection_index_lookup: np.ndarray[int],
        rows_per_block_hint: int = 0,  # 0 -> auto
) -> np.ndarray:
    quantized_output: np.ndarray[int] = np.empty_like(quantized_input) # type: ignore

    # Auto rows-per-block: target ≈ 2 × threads, clamped for cache friendliness
    rows_per_block = rows_per_block_hint
    if rows_per_block == 0:
        threads = numba.get_num_threads()
        target_blocks = threads * 2
        rp = (number_of_rows + target_blocks - 1) // target_blocks  # ceil
        if rp < 16:
            rp = 16
        if rp > 128:
            rp = 128
        rows_per_block = rp

    number_of_blocks = (number_of_rows + rows_per_block - 1) // rows_per_block

    for block_index in numba.prange(number_of_blocks):
        row_start = block_index * rows_per_block
        row_end = row_start + rows_per_block
        if row_end > number_of_rows:
            row_end = number_of_rows

        # Per-block Fenwick scratch buffer (1-based; index 0 unused)
        fenwick_tree: np.ndarray[int] = np.empty(number_of_bins + 1, dtype=np.int32) # type: ignore

        for row_index in range(row_start, row_end):
            median_filter_1d_apply_fenwick_quantized(
                quantized_input[row_index, :],
                reflection_index_lookup,
                window_length,
                fenwick_tree,
                quantized_output[row_index, :],
            )

    return quantized_output

# noinspection t
@blaze_kernel(parallel=True, fastmath=True, cache=True, inline="always", debug=True)
def median_filter_2d_vertical_pass_fenwick_quantized(
        quantized_input: np.ndarray,
        window_length: int,
        number_of_bins: int,
        number_of_rows: int,
        number_of_columns: int,
        reflection_index_lookup: np.ndarray,
        columns_per_block_hint: int = 0,  # 0 -> auto
) -> np.ndarray:
    quantized_output = np.empty_like(quantized_input)

    # Auto columns-per-block: target ≈ 2 × threads, clamped for cache friendliness
    columns_per_block = columns_per_block_hint
    if columns_per_block == 0:
        threads = numba.get_num_threads()
        target_blocks = threads
        cp = (number_of_columns + target_blocks - 1) // target_blocks  # ceil
        if cp < 64:
            cp = 64
        if cp > 256:
            cp = 256
        columns_per_block = cp

    number_of_blocks = (number_of_columns + columns_per_block - 1) // columns_per_block

    for block_index in numba.prange(number_of_blocks):
        col_start = block_index * columns_per_block
        col_end = col_start + columns_per_block
        if col_end > number_of_columns:
            col_end = number_of_columns

        # Per-block scratch (reused across columns in this block)
        fenwick_tree: np.ndarray[int] = np.empty(number_of_bins + 1, dtype=np.int32) #type: ignore
        column_buffer: np.ndarray[int] = np.empty(number_of_rows, dtype=np.uint16) #type: ignore
        output_buffer: np.ndarray[int] = np.empty(number_of_rows, dtype=np.uint16) #type: ignore

        for col_index in range(col_start, col_end):
            # Gather column into a contiguous 1-D buffer
            for row_index in range(number_of_rows):
                column_buffer[row_index] = quantized_input[row_index, col_index]

            # 1-D median kernel over rows
            median_filter_1d_apply_fenwick_quantized(
                column_buffer,
                reflection_index_lookup,
                window_length,
                fenwick_tree,
                output_buffer,
            )

            # Scatter results back to the 2-D output
            for row_index in range(number_of_rows):
                quantized_output[row_index, col_index] = output_buffer[row_index]

    return quantized_output

@blaze_kernel(parallel=True, cache=True, fastmath=True)
def median_filter_2d_horizontal_compute(values_f32: np.ndarray, window_length: int, number_of_bins: int = 2**16) -> np.ndarray:
    if values_f32.size == 0:
        return values_f32

    quantization_bins_validate(number_of_bins)

    # Enforce minimum 3 and odd length
    window_length = value_ensure_odd_increment_if_even(window_length if window_length >= 3 else 3)

    minimum_value, maximum_value = array_2d_min_max_find(values_f32)
    if maximum_value == minimum_value:
        return values_f32.copy()

    scale_factor = quantization_scale_compute(number_of_bins, minimum_value, maximum_value)
    number_of_rows, number_of_columns = values_f32.shape

    (quantized_input,) = arrays_quantize(
        minimum_value,
        number_of_rows,
        number_of_columns,
        scale_factor,
        number_of_bins,
        [values_f32],
    )

    half_window = window_length // 2
    reflection_index_lookup = reflection_index_lookup_table_build(number_of_columns, half_window)

    quantized_result = median_filter_2d_horizontal_pass_fenwick_quantized(
        quantized_input=quantized_input, #type: ignore
        window_length=window_length,
        number_of_bins=number_of_bins,
        number_of_rows=number_of_rows,
        number_of_columns=number_of_columns,
        reflection_index_lookup=reflection_index_lookup,
    )

    (dequantized_result,) = arrays_dequantize(
        minimum_value,
        number_of_rows,
        number_of_columns,
        scale_factor,
        [quantized_result],
    )
    return dequantized_result


@blaze_kernel(parallel=True, cache=True, fastmath=True)
def median_filter_2d_vertical_compute(values_f32: np.ndarray, window_length: int, number_of_bins: int = 2**16) -> np.ndarray:
    """
    Internal: Vertical (column-wise) median filter over a 2-D float32 array.
    Quantizes -> runs Fenwick median column-pass -> dequantizes.
    """
    if values_f32.size == 0:
        return values_f32

    quantization_bins_validate(number_of_bins)

    window_length = value_ensure_odd_increment_if_even(window_length if window_length >= 3 else 3)

    minimum_value, maximum_value = array_2d_min_max_find(values_f32)
    if maximum_value == minimum_value:
        return values_f32.copy()

    scale_factor = quantization_scale_compute(number_of_bins, minimum_value, maximum_value)
    number_of_rows, number_of_columns = values_f32.shape

    (quantized_input,) = arrays_quantize(
        minimum_value,
        number_of_rows,
        number_of_columns,
        scale_factor,
        number_of_bins,
        [values_f32],
    )

    half_window = window_length // 2
    reflection_index_lookup = reflection_index_lookup_table_build(number_of_rows, half_window)

    quantized_result = median_filter_2d_vertical_pass_fenwick_quantized(
        quantized_input=quantized_input,
        window_length=window_length,
        number_of_bins=number_of_bins,
        number_of_rows=number_of_rows,
        number_of_columns=number_of_columns,
        reflection_index_lookup=reflection_index_lookup
    )

    (dequantized_result,) = arrays_dequantize(
        minimum_value,
        number_of_rows,
        number_of_columns,
        scale_factor,
        [quantized_result],
    )
    return dequantized_result


@blaze_kernel(fastmath=True)
def median_filter_2d_both_compute(
        values_f32: np.ndarray,
        horizontal_window_length: int,
        vertical_window_length: int,
        number_of_bins: int = 2**16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Internal: Compute both horizontal (row-wise) and vertical (column-wise) medians over a 2-D float32 array.
    Single quantize -> run both passes -> single dequantize (two outputs).
    """
    if values_f32.size == 0:
        return values_f32, values_f32

    quantization_bins_validate(number_of_bins)

    horizontal_window_length = value_ensure_odd_increment_if_even(horizontal_window_length if horizontal_window_length >= 3 else 3)
    vertical_window_length   = value_ensure_odd_increment_if_even(vertical_window_length   if vertical_window_length   >= 3 else 3)

    minimum_value, maximum_value = array_2d_min_max_find(values_f32)
    if maximum_value == minimum_value:
        return values_f32.copy(), values_f32.copy()

    scale_factor = quantization_scale_compute(number_of_bins, minimum_value, maximum_value)
    number_of_rows, number_of_columns = values_f32.shape

    (quantized_input,) = arrays_quantize(
        minimum_value,
        number_of_rows,
        number_of_columns,
        scale_factor,
        number_of_bins,
        [values_f32],
    )

    half_window_horizontal = horizontal_window_length // 2
    reflection_index_lookup_horizontal = reflection_index_lookup_table_build(number_of_columns, half_window_horizontal)

    quantized_horizontal = median_filter_2d_horizontal_pass_fenwick_quantized(
        quantized_input=quantized_input, # type: ignore
        window_length=horizontal_window_length,
        number_of_bins=number_of_bins,
        number_of_rows=number_of_rows,
        reflection_index_lookup=reflection_index_lookup_horizontal,
    )

    half_window_vertical = vertical_window_length // 2
    reflection_index_lookup_vertical = reflection_index_lookup_table_build(number_of_rows, half_window_vertical)

    quantized_vertical = median_filter_2d_vertical_pass_fenwick_quantized(
        quantized_input=quantized_input,
        window_length=vertical_window_length,
        number_of_bins=number_of_bins,
        number_of_rows=number_of_rows,
        number_of_columns=number_of_columns,
        reflection_index_lookup=reflection_index_lookup_vertical,
    )

    horizontal_f32, vertical_f32 = arrays_dequantize(
        minimum_value,
        number_of_rows,
        number_of_columns,
        scale_factor,
        [
            quantized_horizontal,
            quantized_vertical
         ]
    )
    return horizontal_f32, vertical_f32
