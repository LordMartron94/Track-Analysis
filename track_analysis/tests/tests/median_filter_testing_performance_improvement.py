from typing import List, Tuple, Optional

import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.blaze._internal.basic import value_ensure_odd_increment_if_even
from track_analysis.components.track_analysis.blaze._internal.collections_arrays import array_2d_min_max_find
from track_analysis.components.track_analysis.blaze._internal.data_structures_index_tables import \
    reflection_index_lookup_table_build
from track_analysis.components.track_analysis.blaze._internal.filters_rank import \
    median_filter_2d_horizontal_pass_fenwick_quantized, median_filter_2d_vertical_pass_fenwick_quantized
from track_analysis.components.track_analysis.blaze._internal.quantization import (
    quantization_scale_compute,
    arrays_quantize,
    arrays_dequantize,
)
from track_analysis.components.track_analysis.doctor._internal.model.algorithm_step_map_entry import \
    AlgorithmStepMapEntry
from track_analysis.components.track_analysis.doctor.doctor import Doctor


def _ensure_min3_then_odd(v: int) -> int:
    v = v if v >= 3 else 3
    return v if (v % 2 == 1) else (v + 1)


class MedianFilterDoctorHarness:
    """
    Single-algorithm Doctor steps for the 'both' median path, now fully granular:

      1) min/max
      2) scale
      3) quantize
      4) build LUT (horizontal)
      5) horizontal pass (Fenwick)
      6) build LUT (vertical)
      7) vertical pass (Fenwick)
      8) dequantize (both)

    Warm-up compiles kernels off-path so percentages stay clean.
    """
    def __init__(
            self,
            logger: HoornLogger,
            *,
            num_bins: int = 2**16,
            horizontal_window: int = 7,
            vertical_window: int = 9,
    ):
        self._logger = logger
        self._separator: str = self.__class__.__name__
        self._num_bins = int(num_bins)
        self._horizontal_window = int(horizontal_window)
        self._vertical_window = int(vertical_window)

        # Intermediates
        self._values_f32: Optional[np.ndarray] = None
        self._min_val: Optional[float] = None
        self._max_val: Optional[float] = None
        self._scale: Optional[float] = None
        self._n_rows: Optional[int] = None
        self._n_cols: Optional[int] = None
        self._quantized_input: Optional[np.ndarray] = None
        self._lut_h: Optional[np.ndarray] = None
        self._lut_v: Optional[np.ndarray] = None
        self._h_quantized: Optional[np.ndarray] = None
        self._v_quantized: Optional[np.ndarray] = None
        self._h_out: Optional[np.ndarray] = None
        self._v_out: Optional[np.ndarray] = None

    def __getstate__(self) -> dict:
        """
        Custom method to control object serialization (pickling).

        This is called by cloudpickle. It returns a dictionary representing
        the object's state. We exclude the logger, which contains a
        non-serializable thread lock.
        """
        state = self.__dict__.copy()
        del state['_logger']
        return state

    def __setstate__(self, state: dict) -> None:
        """
        Custom method to control object deserialization (unpickling).

        This is called when the object is recreated in the new process.
        It restores the state. We explicitly set the logger to None, as
        it won't be available in the profiling subprocess.
        """
        self.__dict__.update(state)
        self._logger = None

    def _ensure_inputs(self, values_f32: np.ndarray) -> None:
        if not isinstance(values_f32, np.ndarray) or values_f32.ndim != 2:
            raise ValueError("Expected a 2-D NumPy array.")
        if values_f32.dtype != np.float32:
            raise TypeError("Expected float32 spectrogram for profiling harness.")

        self._values_f32 = values_f32
        self._n_rows, self._n_cols = values_f32.shape

        # Normalize kernel sizes once (matches the method's ensure-odd ≥3)
        self._horizontal_window = value_ensure_odd_increment_if_even(max(3, self._horizontal_window))
        self._vertical_window   = value_ensure_odd_increment_if_even(max(3, self._vertical_window))

    # ---------- zero-arg callables for Doctor ----------

    def _warm_up(self) -> None:
        if self._values_f32 is None:
            raise RuntimeError("Inputs not initialized; call build_single_algorithm_steps first.")

        self._stage_min_max()
        self._stage_scale()
        self._stage_quantize()
        self._stage_build_lut_horizontal()
        self._stage_horizontal_pass()
        self._stage_build_lut_vertical()
        self._stage_vertical_pass()
        self._stage_dequantize()

    def _stage_min_max(self) -> Tuple[float, float]:
        if self._values_f32 is None:
            raise RuntimeError("Inputs not initialized.")
        self._min_val, self._max_val = array_2d_min_max_find(self._values_f32)
        return self._min_val, self._max_val

    def _stage_scale(self) -> float:
        if self._min_val is None or self._max_val is None:
            raise RuntimeError("Run min/max first.")
        self._scale = quantization_scale_compute(self._num_bins, self._min_val, self._max_val)
        return self._scale

    def _stage_quantize(self) -> np.ndarray:
        if self._values_f32 is None or self._scale is None or self._min_val is None:
            raise RuntimeError("Run scale first.")
        (self._quantized_input,) = arrays_quantize(
            self._min_val, self._n_rows, self._n_cols, self._scale, self._num_bins, [self._values_f32]
        )
        return self._quantized_input

    def _stage_build_lut_horizontal(self) -> np.ndarray:
        if self._n_cols is None:
            raise RuntimeError("Shape not initialized.")
        self._lut_h = reflection_index_lookup_table_build(self._n_cols, self._horizontal_window // 2)
        return self._lut_h

    def _stage_horizontal_pass(self) -> np.ndarray:
        if self._quantized_input is None or self._lut_h is None:
            raise RuntimeError("Quantized input or horizontal LUT missing.")
        self._h_quantized = median_filter_2d_horizontal_pass_fenwick_quantized(
            self._quantized_input,
            window_length=self._horizontal_window,
            number_of_bins=self._num_bins,
            number_of_rows=self._n_rows,
            reflection_index_lookup=self._lut_h,
        )
        return self._h_quantized

    def _stage_build_lut_vertical(self) -> np.ndarray:
        if self._n_rows is None:
            raise RuntimeError("Shape not initialized.")
        self._lut_v = reflection_index_lookup_table_build(self._n_rows, self._vertical_window // 2)
        return self._lut_v

    def _stage_vertical_pass(self) -> np.ndarray:
        if self._quantized_input is None or self._lut_v is None:
            raise RuntimeError("Quantized input or vertical LUT missing.")
        self._v_quantized = median_filter_2d_vertical_pass_fenwick_quantized(
            self._quantized_input,
            window_length=self._vertical_window,
            number_of_bins=self._num_bins,
            number_of_rows=self._n_rows,
            reflection_index_lookup=self._lut_v,
            number_of_columns=self._n_cols,
        )
        return self._v_quantized

    def _stage_dequantize(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._h_quantized is None or self._v_quantized is None or self._scale is None or self._min_val is None:
            raise RuntimeError("Run both passes first.")
        self._h_out, self._v_out = arrays_dequantize(
            self._min_val, self._n_rows, self._n_cols, self._scale, [self._h_quantized, self._v_quantized]
        )
        return self._h_out, self._v_out

    # ---------- public ----------

    def build_single_algorithm_steps(
            self, power_db_spectrogram_f32: np.ndarray, include_warmup_step: bool = True
    ) -> List[AlgorithmStepMapEntry]:
        self._ensure_inputs(power_db_spectrogram_f32)

        steps: List[AlgorithmStepMapEntry] = []
        if include_warmup_step:
            steps.append(
                Doctor.preparation_single_algorithm_step_create(
                    step_name="WARM-UP (Numba compile)",
                    funcs=[self._warm_up],
                )
            )

        steps.extend([
            Doctor.preparation_single_algorithm_step_create("min/max",                   [self._stage_min_max]),
            Doctor.preparation_single_algorithm_step_create("scale",                     [self._stage_scale]),
            Doctor.preparation_single_algorithm_step_create("quantize",                  [self._stage_quantize]),
            Doctor.preparation_single_algorithm_step_create("build LUT (horizontal)",    [self._stage_build_lut_horizontal]),
            Doctor.preparation_single_algorithm_step_create("horizontal pass (Fenwick)", [self._stage_horizontal_pass]),
            Doctor.preparation_single_algorithm_step_create("build LUT (vertical)",      [self._stage_build_lut_vertical]),
            Doctor.preparation_single_algorithm_step_create("vertical pass (Fenwick)",   [self._stage_vertical_pass]),
            Doctor.preparation_single_algorithm_step_create("dequantize (both)",         [self._stage_dequantize]),
        ])
        return steps
