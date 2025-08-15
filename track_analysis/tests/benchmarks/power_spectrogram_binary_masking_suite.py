import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Callable

import numpy as np
import torch
from scipy.ndimage import median_filter

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.time_handling import TimeUtils
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.components.track_analysis.wave_scope.wave_scope import WaveScope
from track_analysis.tests.benchmarks.benchmark_suite_interface import IBenchmarkSuite
from track_analysis.tests.constants import LOGGER, TEST_PATH


def hpss_mask_diagnostics(
        S: np.ndarray,
        A_pow: np.ndarray,
        B_pow: np.ndarray,
        *,
        margin_h: float = 1.0,
        margin_p: float = 6.0,
        logger=None,
        title: str = "HPSS Diagnostics",
        eps: float = 1e-12,
) -> dict:
    """
    Compute useful stats for HPSS binary masks made from median-filtered power spectrograms.

    S      : complex STFT, shape (freq, time)
    A_pow  : harmonic median (power)
    B_pow  : percussive median (power)
    margins: librosa-style margins (on magnitude); power thresholds use margin^2

    Returns a dict of metrics and (optionally) logs a human-friendly summary.
    """
    # --- Build masks (power-domain thresholds) ---
    Hmask = (A_pow >= (margin_h * margin_h) * B_pow).astype(np.float32)
    Pmask = (B_pow >= (margin_p * margin_p) * A_pow).astype(np.float32)
    # enforce complementarity
    Pmask = np.minimum(Pmask, 1.0 - Hmask)

    # --- Coverage ratios & conflicts ---
    total = Hmask.size
    h_cov = float(Hmask.mean())                      # fraction of bins assigned to H
    p_cov = float(Pmask.mean())                      # fraction of bins assigned to P
    overlap = float(np.mean((Hmask > 0) & (Pmask > 0)))   # should be ~0 after complement
    holes   = float(np.mean((Hmask == 0) & (Pmask == 0))) # unassigned bins

    # --- Energy accounting (power) ---
    S_pow = (S.real**2 + S.imag**2)
    E_tot = float(S_pow.sum())
    E_H   = float((S_pow * Hmask).sum())
    E_P   = float((S_pow * Pmask).sum())
    E_un  = max(0.0, E_tot - E_H - E_P)

    energy_H_frac  = E_H / (E_tot + eps)
    energy_P_frac  = E_P / (E_tot + eps)
    energy_un_frac = E_un / (E_tot + eps)

    # --- Per-axis coverage diagnostics (how the mask distributes) ---
    def pct(x):
        return {
            "p50": float(np.percentile(x, 50)),
            "p90": float(np.percentile(x, 90)),
            "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)),
        }

    h_per_freq = Hmask.mean(axis=1)  # coverage per frequency bin
    h_per_time = Hmask.mean(axis=0)  # coverage per time frame
    p_per_freq = Pmask.mean(axis=1)
    p_per_time = Pmask.mean(axis=0)

    stats = {
        "shape": S.shape,
        "margins": {"harmonic": margin_h, "percussive": margin_p},
        "coverage": {
            "harmonic": h_cov,
            "percussive": p_cov,
            "overlap": overlap,
            "holes": holes,
        },
        "energy_fractions": {
            "harmonic": energy_H_frac,
            "percussive": energy_P_frac,
            "unassigned": energy_un_frac,
        },
        "per_axis_coverage": {
            "harmonic": {
                "per_freq_pct": pct(h_per_freq),
                "per_time_pct": pct(h_per_time),
            },
            "percussive": {
                "per_freq_pct": pct(p_per_freq),
                "per_time_pct": pct(p_per_time),
            },
        },
    }

    if logger is not None:
        logger.debug(
            f"{title}: shape={S.shape} | margins(H={margin_h}, P={margin_p})\n"
            f"  Coverage   -> H={h_cov:.3f}, P={p_cov:.3f}, overlap={overlap:.5f}, holes={holes:.3f}\n"
            f"  Energy frac-> H={energy_H_frac:.3f}, P={energy_P_frac:.3f}, unassigned={energy_un_frac:.3f}\n"
            f"  H per-freq -> {stats['per_axis_coverage']['harmonic']['per_freq_pct']}\n"
            f"  H per-time -> {stats['per_axis_coverage']['harmonic']['per_time_pct']}\n"
            f"  P per-freq -> {stats['per_axis_coverage']['percussive']['per_freq_pct']}\n"
            f"  P per-time -> {stats['per_axis_coverage']['percussive']['per_time_pct']}",
            separator="HPSSDiag",
        )

    return stats


def _ensure_odd(v: int) -> int:
    return v if (v % 2 == 1) else (v + 1)

def _mae(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.mean(np.abs(diff)))

def binarymask_from_power(A_pow: np.ndarray, B_pow: np.ndarray, *, margin: float = 1.0) -> np.ndarray:
    """
    Librosa-equivalent binary decision using power medians.
    A_mag >= m * B_mag  <=>  A_pow >= (m^2) * B_pow
    """
    thresh = (margin * margin) * B_pow
    return (A_pow >= thresh).astype(A_pow.dtype, copy=False)


# ---------------------------
# Dataclasses for test results
# ---------------------------

@dataclass
class ComponentComparison:
    mae_h_stft: float
    mae_p_stft: float


# ---------------------------
# The Benchmark/Validation Suite
# ---------------------------

class PowerSpectrogramBinaryMaskingSuite(IBenchmarkSuite):
    """
    A simplified suite to compare HPSS binary masking implementations.
    Configuration is set within the `prepare` method for direct editing.
    """

    def __init__(self, logger: HoornLogger):
        super().__init__(logger)
        self._time_utils: TimeUtils = TimeUtils()

    # noinspection PyAttributeOutsideInit
    def prepare(self) -> None:
        # === config ===
        test_audio_path: Path = TEST_PATH
        margin_h: float = 1.0
        margin_p: float = 6.0
        harmonic_time_s: float = 0.75
        percussive_band_hz: float = 400.0

        self._margin_h = margin_h
        self._margin_p = margin_p

        wavecore = WaveCore(self._logger)
        t0 = time.perf_counter()

        audio_samples, audio_sr = wavecore.file_read(test_audio_path)
        self._audio_sr = audio_sr

        # STFT
        self._stft, frame_size, hop_size = wavecore.stft_compute(audio_samples, audio_sr)
        self._frame_size = frame_size
        self._hop_size = hop_size

        # Power (float32, nonnegative)
        power = (np.abs(self._stft).astype(np.float32, copy=False) ** 2).astype(np.float32, copy=False)
        # dB for the WaveCore API (float32)
        power_db = wavecore.power_to_db_convert(np.maximum(1e-12, power)).astype(np.float32, copy=False)

        # Kernels (ensure odd)
        frames_per_second = audio_sr / float(hop_size)
        bin_hz = audio_sr / float(frame_size)
        k_h = int(round(harmonic_time_s * frames_per_second))
        k_p = int(round(percussive_band_hz / bin_hz))
        self._kernel_h = _ensure_odd(max(3, k_h))
        self._kernel_p = _ensure_odd(max(3, k_p))

        # Production call (we want power medians back for binary masking)
        A_pow, B_pow = wavecore.median_filter_compute_harmonic_and_percussive(
            power_db_spectrogram=power_db,
            audio_sample_rate=audio_sr,
            frame_size_samples=frame_size,
            hop_size_samples=hop_size,
            harmonic_kernel_frames=self._kernel_h,
            percussive_kernel_bins=self._kernel_p,
            return_power=True,
            num_bins=4096,
        )

        stats = hpss_mask_diagnostics(
            self._stft,
            A_pow,
            B_pow,
            margin_h=self._margin_h,
            margin_p=self._margin_p,
            logger=self._logger,
            title="HPSS Binary Masking",
        )

        # If you want quick assertions:
        assert stats["coverage"]["overlap"] < 1e-6, "Masks should be complementary"

        # Cache for the masking methods
        self._power_spec = power
        self._A_pow = A_pow.astype(np.float32, copy=False)
        self._B_pow = B_pow.astype(np.float32, copy=False)

        t1 = time.perf_counter()
        self._logger.debug(
            f"Prepared in {self._time_utils.format_time(t1 - t0, round_digits=4)} | "
            f"Kernels: (H={self._kernel_h}, P={self._kernel_p}) | "
            f"Margins: (H={self._margin_h}, P={self._margin_p})",
            separator=self.__class__.__name__,
        )

    @property
    def benchmark_settings(self) -> Tuple[int, int]:
        return 10, 10

    @property
    def benchmark_suite_name(self) -> str:
        return "HPSS Binary Masking"

    def get_methods(self) -> List[Callable]:
        return [
            self.numpy_binary_from_power,
            self.pytorch_cpu_binary_from_power,
            self.pytorch_gpu_binary_from_power,
        ]

    # ------------- Implementations -------------

    def numpy_binary_from_power(self) -> Tuple[np.ndarray, np.ndarray]:
        Hmask = binarymask_from_power(self._A_pow, self._B_pow, margin=self._margin_h)

        Pmask = binarymask_from_power(self._B_pow, self._A_pow, margin=self._margin_p)
        Pmask = np.minimum(Pmask, 1.0 - Hmask)

        return self._stft * Hmask, self._stft * Pmask

    def pytorch_cpu_binary_from_power(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._pytorch_binary_from_power(device="cpu")

    def pytorch_gpu_binary_from_power(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._pytorch_binary_from_power(device="cuda")

    def _pytorch_binary_from_power(self, device: str) -> Tuple[np.ndarray, np.ndarray]:
        harmonic_tensor = torch.from_numpy(self._A_pow).to(device)
        percussive_tensor = torch.from_numpy(self._B_pow).to(device)
        original_stft_tensor = torch.from_numpy(self._stft).to(device)

        harmonic_threshold = (self._margin_h ** 2) * percussive_tensor
        harmonic_mask = (harmonic_tensor >= harmonic_threshold).to(harmonic_tensor.dtype)

        percussive_threshold = (self._margin_p ** 2) * harmonic_tensor
        percussive_mask = (percussive_tensor >= percussive_threshold).to(harmonic_tensor.dtype)
        percussive_mask = torch.minimum(percussive_mask, 1.0 - harmonic_mask)

        harmonic = (original_stft_tensor * harmonic_mask).cpu().numpy()
        percussive = (original_stft_tensor * percussive_mask).cpu().numpy()

        return harmonic, percussive

    def librosa_binary_reference(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a binary-masked reference that is truly equivalent to Librosa's
        internal logic by operating on the magnitude spectrogram.
        """
        S_mag = np.abs(self._stft)

        # Run median filters on magnitude, just like Librosa
        harm_mag = median_filter(S_mag, size=(1, self._kernel_h), mode="reflect")
        perc_mag = median_filter(S_mag, size=(self._kernel_p, 1), mode="reflect")

        # Create binary masks from magnitude
        Hmask = (harm_mag >= self._margin_h * perc_mag).astype(self._stft.dtype)
        Pmask = (perc_mag >= self._margin_p * harm_mag).astype(self._stft.dtype)

        # Ensure masks are complementary
        Pmask = np.minimum(Pmask, 1.0 - Hmask)

        return self._stft * Hmask, self._stft * Pmask


# ---------------------------
# Example runner (and quick visualizer usage)
# ---------------------------

def _visualize(suite: PowerSpectrogramBinaryMaskingSuite):
    visualizer = WaveScope(LOGGER)

    # 0 dB = max amplitude of the ORIGINAL mix; prevents per-axes autoscale weirdness
    visualizer.db_reference_set_from_stft(suite._stft)

    # Fixed dynamic range across panels (+ consistent colormap)
    visualizer.render_options_set(
        top_db=80.0, cmap="magma", use_global_ref=True,
        sample_rate=suite._audio_sr, hop_length=suite._hop_size, n_fft=suite._frame_size
    )

    # --- Optional: show masked-out bins as transparent in the plots -------------
    # Converts exact-zero complex bins (from binary masking) to NaN so PlotNavigator
    # can render them with transparent "bad" color.
    def _complex_zeros_to_nan(X):
        Z = X.copy()
        zero_mask = (Z.real == 0.0) & (Z.imag == 0.0)
        if np.any(zero_mask):
            Z.real[zero_mask] = np.nan
            Z.imag[zero_mask] = np.nan
        return Z
    # ---------------------------------------------------------------------------

    H_np, P_np       = suite.numpy_binary_from_power()
    H_torch, P_torch = suite.pytorch_cpu_binary_from_power()
    H_lib, P_lib     = suite.librosa_binary_reference()

    # If you want transparent holes where the mask is 0, enable this:
    use_transparent_mask = True
    if use_transparent_mask:
        H_np   = _complex_zeros_to_nan(H_np)
        P_np   = _complex_zeros_to_nan(P_np)
        H_torch = _complex_zeros_to_nan(H_torch)
        P_torch = _complex_zeros_to_nan(P_torch)
        H_lib  = _complex_zeros_to_nan(H_lib)
        P_lib  = _complex_zeros_to_nan(P_lib)

    # Prepare once; reuse the Original STFT plot across pages
    orig_plot = visualizer.stft_plot_prepare(suite._stft, title="Original STFT")

    page1 = [
        orig_plot,
        visualizer.stft_plot_prepare(H_np, title="Harmonic (NumPy Binary)"),
        visualizer.stft_plot_prepare(P_np, title="Percussive (NumPy Binary)"),
    ]
    page2 = [
        orig_plot,
        visualizer.stft_plot_prepare(H_torch, title="Harmonic (Torch Binary)"),
        visualizer.stft_plot_prepare(P_torch, title="Percussive (Torch Binary)"),
    ]
    page3 = [
        orig_plot,
        visualizer.stft_plot_prepare(H_lib, title="Harmonic (Librosa Binary Ref)"),
        visualizer.stft_plot_prepare(P_lib, title="Percussive (Librosa Binary Ref)"),
    ]

    visualizer.plot_page_add(plots=page1, page_title="Page 1/3: NumPy Binary")
    visualizer.plot_page_add(plots=page2, page_title="Page 2/3: Torch Binary")
    visualizer.plot_page_add(plots=page3, page_title="Page 3/3: Librosa Reference")
    visualizer.plot_pages_show(main_title="HPSS Binary Masking Comparison")


# ---------------------------
# Script entry
# ---------------------------

if __name__ == "__main__":
    suite = PowerSpectrogramBinaryMaskingSuite(LOGGER)
    suite.prepare()
    _visualize(suite)
