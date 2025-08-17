from typing import Tuple, Iterable, List

import numpy as np

import track_analysis.components.track_analysis.blaze._internal.basic as utils

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.blaze._internal.collections_arrays import array_1d_zero_out, \
    array_2d_min_max_find
from track_analysis.components.track_analysis.blaze._internal.data_structures_fenwick_tree import fenwick_tree_update, \
    fenwick_tree_select_index_by_prefix_sum
from track_analysis.components.track_analysis.blaze._internal.data_structures_index_tables import reflection_index_lookup_table_build
from track_analysis.components.track_analysis.blaze._internal.filters_rank import \
    median_filter_2d_horizontal_pass_fenwick_quantized, median_filter_2d_vertical_pass_fenwick_quantized, \
    median_filter_2d_horizontal_compute, median_filter_2d_vertical_compute, median_filter_2d_both_compute, \
    median_filter_1d_apply_fenwick_quantized
from track_analysis.components.track_analysis.blaze._internal.math import power_of_two_floor_or_zero
from track_analysis.components.track_analysis.blaze._internal.quantization import quantization_scale_compute, \
    arrays_quantize, arrays_dequantize


class Blaze:
    """
    High-Level API for extremely fast computations.

    All of these functions have been meticulously profiled and benchmarked to get the best performance possible
    while maintaining accuracy.
    """
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._separator: str = self.__class__.__name__

    #region INTERNAL

    @staticmethod
    def _arrays_enforce_same_shape(input_arrays: Iterable[np.ndarray],
                                   number_of_rows: int,
                                   number_of_columns: int) -> None:
        empty = True
        for array in input_arrays:
            empty = False
            rows, cols = array.shape
            if rows != number_of_rows or cols != number_of_columns:
                raise ValueError(
                    f"All arrays must share the same shape: "
                    f"expected ({number_of_rows}, {number_of_columns}), "
                    f"got ({rows}, {cols})."
                )
        if empty:
            raise ValueError("At least one array must be provided.")

    #endregion INTERNAL

    #region BASIC

    @staticmethod
    def value_ensure_odd_increment_if_even(value: int):
        """
        Ensures a value is odd by incrementing if it's even.

        Args:
            value (int): The value to check.

        Returns:
            The odd value.
        """

        return utils.value_ensure_odd_increment_if_even(value)

    #endregion

    #region MATH

    @staticmethod
    def power_of_two_floor_or_zero(number: int) -> int:
        """
        Return the greatest power of two less than or equal to the given integer.

        For positive integers, this returns the largest value of the form 2^k such that
        2^k ≤ number. For zero or negative inputs, returns 0.

        Args:
            number: An integer input.

        Returns:
            int: The greatest power of two ≤ `number`, or 0 if `number` ≤ 0.

        Notes:
            - Runs in constant time using bitwise operations (no loops).
            - Commonly used for efficiently initializing binary search step sizes,
              allocating power-of-two–sized buffers, or working with tree-based structures.
            - Equivalent to:
                >>> 1 << (number.bit_length() - 1) if number > 0 else 0

        Examples:
            >>> Blaze.power_of_two_floor_or_zero(37)
            32
            >>> Blaze.power_of_two_floor_or_zero(1)
            1
            >>> Blaze.power_of_two_floor_or_zero(0)
            0
            >>> Blaze.power_of_two_floor_or_zero(-5)
            0
        """
        return power_of_two_floor_or_zero(number)

    #endregion

    #region COLLECTIONS

    #region COLLECTIONS / ARRAYS

    @staticmethod
    def collections_arrays_1d_zero_out(array: np.ndarray) -> None:
        """
       Zero all elements of a 1-D NumPy array **in place**.

       Mutates the provided array; no new array is allocated. The array's dtype is
       preserved (e.g., float → 0.0, int → 0, bool → False). Conceptually equivalent to:
       `array[:] = 0`.

       Args:
           array: A **writable**, 1-D `np.ndarray`. Non-contiguous arrays are supported.

       Returns:
           None

       Raises:
           ValueError: If the array is read-only (write-protected).
           TypeError: If `array` is not a NumPy `ndarray`.

       Notes:
           - **Precondition:** `array.ndim == 1`. (The internal implementation will
             zero any shape, but only 1-D input is supported by this public API.)
           - Time complexity: **O(n)**; Additional memory: **O(1)**.
           - For object dtype arrays, each element is set to Python integer `0`.

       Example:
           >>> x = np.arange(5, dtype=np.int32)
           >>> Blaze.collections_arrays_1d_zero_out(x)
           >>> x
           array([0, 0, 0, 0, 0], dtype=int32)
       """
        return array_1d_zero_out(array)

    @staticmethod
    def collections_arrays_2d_min_max_find(values: np.ndarray) -> Tuple[float, float]:
        """
        Find the minimum and maximum values in a 2-D float32 array.

        This method scans all elements of the array, computing the smallest and largest
        values in a single pass. Internally, it performs a parallel row-wise reduction
        for performance and then combines results across rows.

        Args:
            values: A 2-D NumPy array (dtype float32 recommended for optimal speed).

        Returns:
            Tuple[float, float]: A tuple `(minimum_value, maximum_value)`.

        Notes:
            - Time complexity: O(N·M) where N = number of rows, M = number of columns.
            - Uses parallel execution across rows when Numba is in parallel mode.
            - Dtype of the input array determines dtype of partial computations.

        Example:
            >>> arr = np.array([[1.0, 3.5], [2.2, -5.1]], dtype=np.float32)
            >>> Blaze.collections_arrays_2d_min_max_find(arr)
            (-5.1, 3.5)
        """
        return array_2d_min_max_find(values)

    #endregion

    #endregion

    #region QUANTIZATION

    @staticmethod
    def quantization_scale_compute(number_of_bins: int, minimum_value: float, maximum_value: float) -> float:
        """
        Compute the scale factor for mapping continuous values into discrete bins.

        This is typically used before quantization to determine the multiplier that
        converts a float value in the range [`minimum_value`, `maximum_value`] into a
        bin index in `[0, number_of_bins - 1]`.

        Args:
            number_of_bins: Total number of discrete bins.
            minimum_value: Minimum value in the data range.
            maximum_value: Maximum value in the data range.

        Returns:
            float: The scale factor to use in quantization.

        Example:
            >>> Blaze.quantization_scale_compute(256, 0.0, 1.0)
            255.0
        """
        return quantization_scale_compute(number_of_bins, minimum_value, maximum_value)


    def quantization_arrays_quantize(
            self,
            minimum_value: float,
            scale_factor: float,
            number_of_bins: int,
            *input_arrays: np.ndarray
    ) -> List[np.ndarray]:
        """
        Quantize one or more float32 arrays into uint16 bin indices.

        Args:
            minimum_value: Minimum value in the range of the input data.
            scale_factor: Scale factor returned by `quantization_scale_compute`.
            number_of_bins: Total number of discrete bins.
            *input_arrays: One or more NumPy arrays of shape `(number_of_rows, number_of_columns)`
                           with dtype float32.

        Returns:
            List[np.ndarray]: One quantized uint16 array for each input array, same shape.

        Notes:
            - This function supports multiple arrays in a single pass for performance.
            - Each array to quantize **MUST** have the same shape (same number of rows and columns). Otherwise this will not give you correct results.
            - Output dtype is uint16; therefore `number_of_bins` must be in [2, 65536].
            - Values below `minimum_value` clamp to 0; values at/above the top range clamp to `number_of_bins - 1`.

        Raises:
            ValueError: If one of the arrays doesn't have the same shape.

        Example:
            >>> scale = Blaze.quantization_scale_compute(256, 0.0, 1.0)
            >>> q1, q2 = Blaze.quantization_arrays_quantize(0.0, scale, 256, arr1, arr2)
        """
        number_of_rows, number_of_columns = input_arrays[0].shape
        self._arrays_enforce_same_shape(input_arrays, number_of_rows, number_of_columns)

        return arrays_quantize(minimum_value, number_of_rows, number_of_columns, scale_factor,  number_of_bins, list(input_arrays))

    def quantization_arrays_dequantize(
            self,
            minimum_value: float,
            scale_factor: float,
            *quantized_arrays: np.ndarray
    ) -> List[np.ndarray]:
        """
        Dequantize one or more uint16 arrays back into float32 values.

        Args:
            minimum_value: Minimum value in the original range before quantization.
            scale_factor: Scale factor returned by `quantization_scale_compute`.
            *quantized_arrays: One or more NumPy arrays of shape `(number_of_rows, number_of_columns)`
                               with dtype uint16.

        Notes:
            - Each array to dequantize **MUST** have the same shape (same number of rows and columns). Otherwise this will not give you correct results.

        Returns:
            List[np.ndarray]: One dequantized float32 array for each quantized input array.

        Raises:
            ValueError: If one of the arrays doesn't have the same shape.

        Example:
            >>> dq1, dq2 = Blaze.quantization_arrays_dequantize(0.0, scale, q1, q2)
        """
        number_of_rows, number_of_columns = quantized_arrays[0].shape
        self._arrays_enforce_same_shape(quantized_arrays, number_of_rows, number_of_columns)

        return arrays_dequantize(minimum_value, number_of_rows, number_of_columns, scale_factor, list(quantized_arrays))

    #endregion

    #region DATA_STRUCTURES

    #region DATA_STRUCTURES / INDEX_TABLES

    @staticmethod
    def data_structures_index_tables_reflection_lookup_table_build(source_length: int, padding_width: int) -> np.ndarray:
        """
        Build a lookup table that maps each index in a padded view back to a valid
        index of the original array using 'reflect' (half-sample symmetric) boundaries.

        Args:
            source_length: Length of the original (unpadded) array.
            padding_width: Number of padded elements to add on both the left and right sides.

        Returns:
            np.ndarray: A 1-D integer lookup table of shape (source_length + 2 * padding_width,).
            Element k gives the source index (in [0, source_length - 1]) that should be read for
            padded position k, where padded positions conceptually cover indices
            [-padding_width, ..., source_length + padding_width - 1].

        Notes:
            The 'reflect' mode reflects about the edge of the last sample (edge value is repeated),
            also called half-sample symmetric reflection. Formally, for padded index k:
                r = (k - padding_width) mod (2 * source_length)
                lookup[k] = r if r < source_length else (2 * source_length - 1 - r)
            This matches SciPy’s ndimage definition of mode='reflect'.

        Examples:
            For source_length=5 and padding_width=2, the function returns:
            array([1, 0, 0, 1, 2, 3, 4, 4, 3])
            which corresponds to reflecting indices around the edges with the edge
            samples (0 and 4) repeated.
        """
        return reflection_index_lookup_table_build(source_length, padding_width)

    #endregion

    #region DATA_STRUCTURES / FENWICK_TREE

    @staticmethod
    def data_structures_fenwick_tree_update(tree: np.ndarray, index: int, delta: int) -> None:
        """
        Add a value to one position of a Fenwick tree (Binary Indexed Tree).

        This performs the standard BIT point-update:
        it adds `delta` to the element at **0-based** logical position `index`
        (the underlying Fenwick array is **1-based**, with `tree[0]` unused),
        and propagates the change upward using the least-significant set bit
        (`i += i & -i`).

        Args:
            tree: A 1-D NumPy array representing a **1-based** Fenwick tree.
                  Length must be `n + 1`, where `n` is the number of logical elements;
                  `tree[0]` is unused.
            index: **0-based** logical index in `[0, len(tree) - 2]` to update.
            delta: Amount to add to that position (may be negative; ensure your use
                   case keeps prefix sums valid if you rely on rank/selection queries).

        Returns:
            None

        Notes:
            - Time complexity: **O(log n)**; space: **O(1)**.
            - Implementation uses the classic `i += i & -i` step to climb the tree,
              as in standard Fenwick tree definitions.
            - Fenwick trees are typically stored 1-based; this API accepts a
              0-based `index` and adjusts internally.

        Example:
            >>> # 5 logical elements -> tree length = 6 (index 0 unused)
            >>> tree = np.zeros(6, dtype=np.int64)
            >>> # add +3 at logical index 2
            >>> Blaze.data_structures_fenwick_tree_update(tree, index=2, delta=3)
            >>> tree
            array([0, 0, 0, 3, 0, 3])  # exact layout depends on sums stored
        """
        return fenwick_tree_update(tree, index, delta)

    @staticmethod
    def data_structures_fenwick_tree_select_index_by_prefix_sum(fenwick_tree: np.ndarray, target_prefix_sum: int) -> int:
        """
        Select the smallest index whose prefix sum is at least the requested value (lower_bound on prefix sums).

        This performs the classic Fenwick/BIT “find k-th” operation via binary lifting:
        given a Binary Indexed Tree with non-negative values, it returns the minimal 1-based
        index `i` such that `prefix_sum(i) >= target_prefix_sum`.

        Args:
            fenwick_tree:
                A 1-D NumPy array representing a **1-based** Fenwick tree. Element at index 0
                is unused; valid tree indices are `1..len(fenwick_tree)-1`. All stored values
                must be non-negative so that prefix sums are monotonic.
            target_prefix_sum:
                The target cumulative sum to locate (commonly called `k` in literature).

        Returns:
            int: The selected **1-based** index `i` where `prefix_sum(i) >= target_prefix_sum`.
            If `target_prefix_sum` is greater than the total sum, returns `len(fenwick_tree)`
            as a sentinel (one past the last valid index). If the tree is empty, returns `0`.

        Notes:
            - Time complexity: O(log N). Space: O(1).
            - This is equivalent to a `lower_bound` on the implicit prefix-sum array
              maintained by the Fenwick tree. Implementation follows the standard
              binary-lifting search used for BIT order statistics.

        Example:
            Suppose the tree encodes counts over 8 bins (tree length = 9; index 0 unused).
            If the cumulative counts are [1, 3, 3, 7, 8, 8, 10, 12], then
            `data_structures_fenwick_tree_select_index_by_prefix_sum(tree, 7)` returns `4`
            because `prefix_sum(4) == 7` and it is the first index whose prefix sum
            is at least 7.
        """

        return fenwick_tree_select_index_by_prefix_sum(fenwick_tree, target_prefix_sum)

    #endregion

    #endregion

    #region FILTERS

    #region FILTERS / RANK

    #region FILTERS / RANK / MEDIAN

    #region FILTERS / RANK / MEDIAN / KERNELS (internal)

    @staticmethod
    def filters_rank_median_kernels_1d_apply_fenwick_quantized(
            quantized_values: np.ndarray[int],
            reflection_index_lookup: np.ndarray[int],
            window_length: int,
            fenwick_tree: np.ndarray[int],
            output_quantized_values: np.ndarray[int],
    ) -> None:
        """
        Apply a sliding **median** to a 1-D *quantized* signal using a Fenwick tree (Binary Indexed Tree).

        This computes the order-statistic median in each window by maintaining a frequency
        table in a Fenwick tree and selecting the minimal value whose cumulative frequency
        reaches the median rank (i.e., a lower_bound on prefix sums). This approach is a
        standard O(log M) per step method for sliding medians, where M is the number of bins.

        Boundary handling:
            Provide `reflection_index_lookup = Blaze.data_structures_index_tables_reflection_lookup_table_build(n, padding_width)`
            where `padding_width = window_length // 2`. Indices outside the signal are mapped using
            SciPy-style 'reflect' (half-sample symmetric) behavior.

        Args:
            quantized_values:
                1-D array of **bin indices** in `[0, num_bins - 1]`. Length `n`.
            reflection_index_lookup:
                Lookup table of length `n + 2 * (window_length // 2)` that maps padded positions
                to valid source indices under 'reflect' boundaries.
            window_length:
                Size of the sliding window (should be odd). For even windows, this computes the
                **upper median** (rank = floor(k/2) + 1).
            fenwick_tree:
                Work buffer for the frequency Fenwick tree; length **num_bins + 1** (1-based; index 0 unused).
                Must be integer dtype (e.g., `int64`) and will be zeroed by the routine.
            output_quantized_values:
                Preallocated output array of length `n`, filled in-place with median bin indices.

        Returns:
            None. Results are written into `output_quantized_values`.

        Complexity:
            O(n · log M) time, O(M) extra space, where M = number of bins.

        Notes:
            - All frequencies are non-negative; the Fenwick tree enables `lower_bound` by prefix sum
              to select the median efficiently.
            - Ensure `window_length` ≥ 1 and `window_length` ≤ (effective padded length).
            - Generally used internally within the library, but provided publically for convenience.

        Example:
            >>> # bins in [0, 255], 1-D signal of length n
            >>> lut = Blaze.data_structures_index_tables_reflection_lookup_table_build(n, padding_width=window_length // 2)
            >>> fenwick = np.zeros(256 + 1, dtype=np.int64)
            >>> out = np.empty(n, dtype=np.int32)
            >>> Blaze.filters_rank_median_kernels_1d_apply_fenwick_quantized(xq, lut, window_length, fenwick, out)
        """
        median_filter_1d_apply_fenwick_quantized(
            quantized_values,
            reflection_index_lookup,
            window_length,
            fenwick_tree,
            output_quantized_values,
        )

    #endregion FILTERS / RANK / MEDIAN / KERNELS (internal)

    #region FILTERS / RANK / MEDIAN / PASSES (internal)

    @staticmethod
    def filters_rank_median_passes_2d_horizontal_fenwick_quantized(
            quantized_input: np.ndarray[int],
            *,
            window_length: int,
            number_of_bins: int,
            number_of_rows: int,
            reflection_index_lookup: np.ndarray[int],
            rows_per_block_hint: int = 0,
    ) -> np.ndarray:
        """
        Apply a **horizontal (row-wise)** sliding median to a 2-D **quantized** array using a Fenwick tree.

        This pass runs the 1‑D Fenwick-based order-statistic median along each row, using
        reflect boundary handling (half-sample symmetric). Work is partitioned in row blocks
        for cache efficiency and parallel throughput; when `rows_per_block_hint` is `0`, an
        auto-tuned block size is selected based on the number of threads.

        Args:
            quantized_input:
                2-D array of dtype `uint16` with shape `(number_of_rows, number_of_columns)`.
                Values are bin indices in `[0, number_of_bins - 1]`.
            window_length:
                Size of the sliding window (odd strongly recommended). For even windows, the
                implementation returns the upper median (rank = floor(k/2) + 1).
            number_of_bins:
                Total number of discrete bins. The internal Fenwick tree uses length `number_of_bins + 1`
                (1-based; index 0 unused).
            number_of_rows:
                Row count of `quantized_input`.
            reflection_index_lookup:
                The index lookup for reflection.
            rows_per_block_hint:
                Optional block size hint (rows per block). If set to `0`, the routine auto-selects
                a value targeting roughly twice the number of threads, clamped to `[16, 128]`.

        Returns:
            np.ndarray: A new `uint16` array of the same shape containing the row-wise median
            bin indices for each window position.

        Notes:
            - Time complexity: O(number_of_rows × number_of_columns × log(number_of_bins)).
            - Memory: O(number_of_bins) scratch per block for the Fenwick tree.
            - Boundary handling uses reflect (edge value repeated).
            - Generally used internally within the library, but provided publically for convenience.

        Example:
            >>> out = Blaze.filters_rank_median_passes_2d_horizontal_fenwick_quantized(xq, 7, 256, nrows )
        """
        return median_filter_2d_horizontal_pass_fenwick_quantized(
            quantized_input,
            window_length=window_length,
            number_of_bins=number_of_bins,
            number_of_rows=number_of_rows,
            reflection_index_lookup=reflection_index_lookup,
            rows_per_block_hint=rows_per_block_hint,
        )


    @staticmethod
    def filters_rank_median_passes_2d_vertical_fenwick_quantized(
            quantized_input: np.ndarray,
            *,
            window_length: int,
            number_of_bins: int,
            number_of_rows: int,
            number_of_columns: int,
            reflection_index_lookup: np.ndarray,
            columns_per_block_hint: int = 0,
    ) -> np.ndarray:
        """
        Apply a **vertical (column-wise)** sliding median to a 2-D **quantized** array using a Fenwick tree.

        This pass runs the 1‑D Fenwick-based order-statistic median down each column, with reflect
        boundary handling over the **row** axis. Columns are processed in blocks for cache locality
        and parallel throughput; when `columns_per_block_hint` is `0`, an auto-tuned block size is
        selected based on the number of threads.

        Args:
            quantized_input:
                2-D array of dtype `uint16` with shape `(number_of_rows, number_of_columns)`.
                Values are bin indices in `[0, number_of_bins - 1]`.
            window_length:
                Size of the sliding window (odd strongly recommended). For even windows, the
                implementation returns the upper median (rank = floor(k/2) + 1).
            number_of_bins:
                Total number of discrete bins. The internal Fenwick tree uses length `number_of_bins + 1`
                (1-based; index 0 unused).
            number_of_rows:
                Row count of `quantized_input`.
            number_of_columns:
                Column count of `quantized_input`.
            reflection_index_lookup:
                The index lookup for reflection.
            columns_per_block_hint:
                Optional block size hint (columns per block). If set to `0`, the routine auto-selects
                a value targeting roughly twice the number of threads, clamped to `[64, 256]`.

        Returns:
            np.ndarray: A new `uint16` array of the same shape containing the column-wise median
            bin indices for each window position.

        Notes:
            - Time complexity: O(number_of_rows × number_of_columns × log(number_of_bins)).
            - Memory: O(number_of_bins) scratch per block for the Fenwick tree, plus 2 temporary
              1‑D arrays of length `number_of_rows` for gather/scatter.
            - Boundary handling uses reflect (edge value repeated) along the row axis.
            - Generally used internally within the library, but provided publically for convenience.

        Example:
            >>> out = Blaze.filters_rank_median_passes_2d_vertical_fenwick_quantized(xq, 7, 256, nrows, ncols, reflection_index_lookup)
        """
        return median_filter_2d_vertical_pass_fenwick_quantized(
            quantized_input,
            window_length=window_length,
            number_of_bins=number_of_bins,
            number_of_rows=number_of_rows,
            number_of_columns=number_of_columns,
            reflection_index_lookup=reflection_index_lookup,
            columns_per_block_hint=columns_per_block_hint,
        )

    #endregion FILTERS / RANK / MEDIAN / PASSES (internal)

    @staticmethod
    def filters_rank_median_2d_horizontal_compute(values_f32: np.ndarray, window_length: int, number_of_bins: int = 2 ** 16) -> np.ndarray:
        """
        Apply a **horizontal (row-wise)** median filter to a 2-D float32 array.

        This routine quantizes the input to `uint16` bins, runs an efficient Fenwick-tree–
        based order-statistic median along each row with reflect boundary handling, and
        dequantizes the result back to float32.

        Returns a new float32 array; the input is not modified.

        Args:
            values_f32:
                2-D NumPy array of dtype float32 with shape `(rows, columns)`.
            window_length:
                Size of the sliding window (odd strongly recommended). If even, the window is
                incremented by one to enforce odd length. Minimum effective length is 3.
            number_of_bins:
                Number of quantization bins (default `65536`). Must be ≥ 2.

        Returns:
            np.ndarray: A new float32 array of the same shape containing the row-wise median results.

        Notes:
            - Boundary handling: **reflect** (half-sample symmetric).
            - Complexity: O(rows × cols × log(number_of_bins)).
            - The Fenwick tree enables an O(log M) per-position selection of the median, where M is the number of bins.

        Example:
            >>> out = Blaze.filters_rank_median_2d_horizontal_compute(spec, window_length=7, number_of_bins=256)
        """
        return median_filter_2d_horizontal_compute(values_f32, window_length, number_of_bins)


    @staticmethod
    def filters_rank_median_2d_vertical_compute(values_f32: np.ndarray, window_length: int, number_of_bins: int = 2 ** 16) -> np.ndarray:
        """
        Apply a **vertical (column-wise)** median filter to a 2-D float32 array.

        This routine quantizes the input to `uint16` bins, runs a Fenwick-tree median down
        each column with reflect boundary handling (over the row axis), and dequantizes the
        result back to float32.

        Returns a new float32 array; the input is not modified.

        Args:
            values_f32:
                2-D NumPy array of dtype float32 with shape `(rows, columns)`.
            window_length:
                Size of the sliding window (odd strongly recommended). If even, the window is
                incremented by one to enforce odd length. Minimum effective length is 3.
            number_of_bins:
                Number of quantization bins (default `65536`). Must be ≥ 2.

        Returns:
            np.ndarray: A new float32 array of the same shape containing the column-wise median results.

        Notes:
            - Boundary handling: **reflect** along the row axis.
            - Complexity: O(rows × cols × log(number_of_bins)).

        Example:
            >>> out = Blaze.filters_rank_median_2d_vertical_compute(spec, window_length=7, number_of_bins=1024)
        """
        return median_filter_2d_vertical_compute(values_f32, window_length, number_of_bins)


    @staticmethod
    def filters_rank_median_2d_both_compute(
            values_f32: np.ndarray,
            *,
            horizontal_window_length: int,
            vertical_window_length: int,
            number_of_bins: int = 2**16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply both **horizontal** (row-wise) and **vertical** (column-wise) median filters to a 2-D float32 array.

        The function performs a single quantization pass, executes both Fenwick-based median passes,
        and then dequantizes both outputs—minimizing redundant work.

        Returns a new float32 array; the input is not modified.

        Args:
            values_f32:
                2-D NumPy array of dtype float32 with shape `(rows, columns)`.
            horizontal_window_length:
                Sliding window size for the horizontal pass (odd enforced; min 3).
            vertical_window_length:
                Sliding window size for the vertical pass (odd enforced; min 3).
            number_of_bins:
                Number of quantization bins (default `65536`). Must be ≥ 2.

        Returns:
            Tuple[np.ndarray, np.ndarray]: `(horizontal_result, vertical_result)`, both new float32 arrays
            with the same shape as the input.

        Notes:
            - Boundary handling: reflect; horizontal pass reflects over columns, vertical pass over rows.
            - Complexity: Two passes, each O(rows × cols × log(number_of_bins)).
            - Performs one quantize and one dequantize (for two outputs) for efficiency.

        Example:
            >>> h, v = Blaze.filters_rank_median_2d_both_compute(spec, horizontal_window_length=7, vertical_window_length=9, number_of_bins=2048)
        """
        return median_filter_2d_both_compute(values_f32, horizontal_window_length, vertical_window_length, number_of_bins)

    #endregion FILTERS / RANK / MEDIAN

    #endregion FILTERS / RANK

    #endregion FILTERS
