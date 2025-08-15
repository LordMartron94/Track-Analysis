from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from track_analysis.components.md_common_python.py_common.logging import HoornLogger


@dataclass
class AxisProfile:
    label: str
    min: float
    median: float
    max: float


@dataclass
class ComparisonStats:
    name: str
    shape: Tuple[int, ...]
    mae: float
    rmse: float
    max_abs: float
    p50: float
    p90: float
    p95: float
    p99: float
    p999: float
    mean_relative_error: float
    interior_mae: Optional[float] = None
    border_mae: Optional[float] = None
    axis0_profile: Optional[AxisProfile] = None  # usually "freq"
    axis1_profile: Optional[AxisProfile] = None  # usually "time"


class MedianFilterDiagnostics:
    """
    Compare two arrays (yours vs reference) and log robust stats.
    Assumes 2D (freq, time) by default, but works for any equal-shaped arrays.
    """

    def __init__(self, logger: HoornLogger, axis_labels: Tuple[str, str] = ("freq", "time")):
        self._logger = logger
        self._axis_labels = axis_labels
        self._sep = self.__class__.__name__

    # noinspection t
    def compare(
            self,
            name: str,
            A: np.ndarray,
            B: np.ndarray,
            *,
            kernel_h: Optional[int] = None,  # horizontal (time) kernel width
            kernel_v: Optional[int] = None,  # vertical (freq) kernel height
            eps: float = 1e-12,
            cast_dtype: Optional[np.dtype] = np.float64,
    ) -> ComparisonStats:
        """
        Compute detailed error metrics between A (yours) and B (reference).

        kernel_h/kernel_v are optional and only used to split interior vs border.
        """
        if A.shape != B.shape:
            raise ValueError(f"Shape mismatch: {A.shape=} vs {B.shape=}")

        if cast_dtype is not None:
            A = A.astype(cast_dtype, copy=False)
            B = B.astype(cast_dtype, copy=False)

        diff = A - B
        ad = np.abs(diff)

        mae = float(ad.mean())
        rmse = float(np.sqrt((diff * diff).mean()))
        max_abs = float(ad.max())
        p50, p90, p95, p99, p999 = [float(x) for x in np.percentile(ad, [50, 90, 95, 99, 99.9])]

        denom = np.maximum(np.abs(B), eps)
        mre = float((ad / denom).mean())

        axis0_prof: Optional[AxisProfile] = None
        axis1_prof: Optional[AxisProfile] = None
        if A.ndim == 2:
            # axis0 profile (vary along freq; mean over time)
            mae_per_axis0 = ad.mean(axis=1)
            axis0_prof = AxisProfile(
                label=self._axis_labels[0],
                min=float(mae_per_axis0.min()),
                median=float(np.median(mae_per_axis0)),
                max=float(mae_per_axis0.max()),
            )
            # axis1 profile (vary along time; mean over freq)
            mae_per_axis1 = ad.mean(axis=0)
            axis1_prof = AxisProfile(
                label=self._axis_labels[1],
                min=float(mae_per_axis1.min()),
                median=float(np.median(mae_per_axis1)),
                max=float(mae_per_axis1.max()),
            )

        interior_mae: Optional[float] = None
        border_mae: Optional[float] = None

        if A.ndim == 2 and kernel_h and kernel_v:
            half_h = kernel_h // 2  # along time (last axis)
            half_v = kernel_v // 2  # along freq (first axis)
            H, W = A.shape

            border_mask = np.zeros((H, W), dtype=bool)
            if half_v > 0:
                border_mask[:half_v, :] = True
                border_mask[-half_v:, :] = True
            if half_h > 0:
                border_mask[:, :half_h] = True
                border_mask[:, -half_h:] = True

            interior_mask = ~border_mask
            if interior_mask.any():
                interior_mae = float(ad[interior_mask].mean())
            if border_mask.any():
                border_mae = float(ad[border_mask].mean())

        # ---- Logging (debug) ----
        self._logger.debug(
            f"=== {name} comparison ===\n"
            f"shape: {A.shape}\n"
            f"MAE: {mae:.8g} | RMSE: {rmse:.8g} | MaxAbs: {max_abs:.8g}\n"
            f"AbsErr percentiles -> P50: {p50:.8g}  P90: {p90:.8g}  "
            f"P95: {p95:.8g}  P99: {p99:.8g}  P99.9: {p999:.8g}\n"
            f"Mean Relative Error: {mre:.8g}",
            separator=self._sep,
        )

        if axis0_prof is not None and axis1_prof is not None:
            self._logger.debug(
                f"Per-{axis0_prof.label} MAE  -> min={axis0_prof.min:.4g}  "
                f"median={axis0_prof.median:.4g}  max={axis0_prof.max:.4g}\n"
                f"Per-{axis1_prof.label} MAE  -> min={axis1_prof.min:.4g}  "
                f"median={axis1_prof.median:.4g}  max={axis1_prof.max:.4g}",
                separator=self._sep,
            )

        if interior_mae is not None or border_mae is not None:
            self._logger.debug(
                f"Interior MAE: {interior_mae if interior_mae is not None else float('nan'):.8g} | "
                f"Border MAE: {border_mae if border_mae is not None else float('nan'):.8g}",
                separator=self._sep,
            )

        return ComparisonStats(
            name=name,
            shape=A.shape,
            mae=mae,
            rmse=rmse,
            max_abs=max_abs,
            p50=p50,
            p90=p90,
            p95=p95,
            p99=p99,
            p999=p999,
            mean_relative_error=mre,
            interior_mae=interior_mae,
            border_mae=border_mae,
            axis0_profile=axis0_prof,
            axis1_profile=axis1_prof,
        )
