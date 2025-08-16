import os
from typing import List, Callable, Tuple, Dict

import numpy as np
import librosa
from scipy.ndimage import median_filter

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.components.track_analysis.wave_scope.wave_scope import WaveScope
from track_analysis.tests.benchmarks.benchmark_suite_interface import IBenchmarkSuite
from track_analysis.tests.constants import LOGGER, TEST_PATH


class HPSSBenchmarkSuite(IBenchmarkSuite):
    """
    Fair HPSS benchmark:
      - Our pipeline: full STFT -> power -> dB -> (dB median) -> (power) -> binary masks -> masked STFTs
      - Librosa baseline: identical steps implemented with librosa/scipy, same params, no ISTFT
    """

    def __init__(self, logger: HoornLogger):
        super().__init__(logger)
        self._separator: str = self.__class__.__name__
        self._wave_core: WaveCore = WaveCore(logger)

        self._profiles: Dict[str, Tuple[int, int | str, int, bool, bool, int]] = {
            "Default": (25, "auto", 1, True, True, 3),
            "Quick CI Smoke": (8, "auto", 1, False, False, 0),
            "Peak Throughput": (15, "auto", max(1, os.cpu_count() or 1), False, False, 0),
            "Peak Throughput with Memory": (15, "auto", max(1, os.cpu_count() or 1), False, True, 3)
        }
        self._chosen: str = "Peak Throughput with Memory"

    @staticmethod
    def _ensure_min3_then_odd(v: int) -> int:
        v = v if v >= 3 else 3
        return v if (v % 2 == 1) else (v + 1)

    def prepare(self) -> None:
        # 1) Shared input (mono, float32, fixed sr)
        self._audio, self._sample_rate = self._wave_core.file_read(
            TEST_PATH, output_sample_rate=22050, convert_to_mono=True, output_dtype=np.float32
        )

        # 2) STFT geometry — match your STFTCalculator:
        #    hop = frame_size * overlap_factor, center=True, window=np.hanning
        self._stft_frame_size_ms = 93
        self._stft_overlap_factor = 0.25
        self._frame_size_samples = int(self._sample_rate * self._stft_frame_size_ms / 1000.0)
        self._hop_length = int(self._frame_size_samples * self._stft_overlap_factor)
        self._n_fft = self._frame_size_samples
        self._win_length = self._frame_size_samples
        self._window_array = np.hanning(self._win_length).astype(np.float32)

        # 3) Kernel sizes (same as in your tests)
        frames_per_second = self._sample_rate / float(self._hop_length)
        hertz_per_bin = self._sample_rate / float(self._frame_size_samples)

        median_filter_harmonic_time_s = 0.75
        median_filter_percussive_band_hz = 400.0

        harmonic_kernel_frames_raw = int(round(median_filter_harmonic_time_s * frames_per_second))
        percussive_kernel_bins_raw = int(round(median_filter_percussive_band_hz / hertz_per_bin))

        self._harmonic_kernel_frames = self._ensure_min3_then_odd(harmonic_kernel_frames_raw)
        self._percussive_kernel_bins = self._ensure_min3_then_odd(percussive_kernel_bins_raw)

        # 4) Common HPSS params
        self._power_exponent = 2.0
        self._margin_h = 1.0
        self._margin_p = 6.0
        self._num_bins = 2048
        self._top_db = 80

    @property
    def benchmark_settings(self) -> Tuple[int, int | str, int, bool, bool, int]:
        return self._profiles[self._chosen]

    @property
    def benchmark_suite_name(self) -> str:
        return f"Harmonic-Percussive Source Separation (Fair, Core Pipeline) [profile={self._chosen}]"

    def get_methods(self) -> List[Callable]:
        return [
            self._own_hpss_core_pipeline,
            self._librosa_hpss_core_pipeline_binary,
            self._librosa_hpss_core_pipeline_softmask,  # optional reference
        ]

    # --------------------------
    # Our core pipeline (no ISTFT)
    # --------------------------
    def _own_hpss_core_pipeline(self):
        # Use your integrated pipeline: it performs STFT -> power -> dB -> median(dB) -> power -> binary masks -> masked STFT
        # Returns (H_stft, P_stft); no ISTFT here for fairness.
        return self._wave_core.hpss_decompose_pipeline(
            audio=self._audio,
            output_sample_rate=self._sample_rate,
            convert_to_mono=True,
            dtype=np.float32,
            stft_overlap_factor=self._stft_overlap_factor,
            stft_frame_size_ms=self._stft_frame_size_ms,
            stft_window_func=np.hanning,
            power_compute_exponent=self._power_exponent,
            power_to_db_db_ref=np.max,
            median_filter_harmonic_time_s=0.75,
            median_filter_percussive_band_hz=400.0,
            median_filter_harmonic_kernel_frames=self._harmonic_kernel_frames,
            median_filter_percussive_kernel_bins=self._percussive_kernel_bins,
            median_filter_num_bins=self._num_bins,
            harmonic_mask_margin=self._margin_h,
            percussive_mask_margin=self._margin_p,
        )

    # -----------------------------------------------
    # Librosa/scipy core pipeline, binary masks (fair)
    # -----------------------------------------------
    def _librosa_hpss_core_pipeline_binary(self):
        # STFT (match our geometry exactly)
        S = librosa.stft(
            y=self._audio,
            n_fft=self._n_fft,
            hop_length=self._hop_length,
            win_length=self._win_length,
            window=self._window_array,  # exact same window array
            center=True,
        )

        # Power -> dB (same ref, optional clamp to top_db)
        P = (np.abs(S) ** self._power_exponent).astype(np.float32)
        D = librosa.power_to_db(P, ref=np.max, top_db=self._top_db)

        # Median filters in dB (same kernels)
        Hdb = median_filter(D, size=(1, self._harmonic_kernel_frames), mode="reflect")
        Pdb = median_filter(D, size=(self._percussive_kernel_bins, 1), mode="reflect")

        # dB -> power for margin tests
        Hpow = np.power(10.0, Hdb / 10.0, dtype=np.float32)
        Ppow = np.power(10.0, Pdb / 10.0, dtype=np.float32)

        # Binary masks (same rules as your hpss_decompose)
        h_mask = (Hpow >= (self._margin_h ** 2) * Ppow)
        p_mask = (Ppow >= (self._margin_p ** 2) * Hpow) & (~h_mask)

        # Apply masks (no ISTFT)
        _H = S * h_mask.astype(np.float32)
        _P = S * p_mask.astype(np.float32)
        return _H, _P

    # ------------------------------------------------
    # Librosa/scipy core pipeline, soft masks (optional)
    # ------------------------------------------------
    def _librosa_hpss_core_pipeline_softmask(self):
        # STFT (match geometry)
        S = librosa.stft(
            y=self._audio,
            n_fft=self._n_fft,
            hop_length=self._hop_length,
            win_length=self._win_length,
            window=self._window_array,
            center=True,
        )

        # Power -> dB
        P = (np.abs(S) ** self._power_exponent).astype(np.float32)
        D = librosa.power_to_db(P, ref=np.max, top_db=self._top_db)

        # Median in dB
        Hdb = median_filter(D, size=(1, self._harmonic_kernel_frames), mode="reflect")
        Pdb = median_filter(D, size=(self._percussive_kernel_bins, 1), mode="reflect")

        # dB -> power (for softmask)
        Hpow = np.power(10.0, Hdb / 10.0, dtype=np.float32)
        Ppow = np.power(10.0, Pdb / 10.0, dtype=np.float32)

        # Soft masks (same power exponent)
        mh = librosa.util.softmask(Hpow, Ppow * self._margin_h, power=self._power_exponent)
        mp = librosa.util.softmask(Ppow, Hpow * self._margin_p, power=self._power_exponent)

        _H = S * mh
        _P = S * mp
        return _H, _P

def _complex_zeros_to_nan(X: np.ndarray) -> np.ndarray:
    """Turn exact-zero complex bins into NaN so WaveScope renders them transparent."""
    Z = X.copy()
    zero_mask = (Z.real == 0.0) & (Z.imag == 0.0)
    if np.any(zero_mask):
        Z.real[zero_mask] = np.nan
        Z.imag[zero_mask] = np.nan
    return Z

def visualize_hpss_suite(suite: HPSSBenchmarkSuite, *, make_transparent_binary: bool = True) -> None:
    """
    Produce consistent, fair visualizations for HPSSBenchmarkSuite.
    - Uses a shared global 0 dB reference from the ORIGINAL STFT.
    - Fixed top_dB, colormap, and seconds/Hz axes across all panels.
    - Shows: our binary H/P, librosa binary H/P, librosa soft-mask H/P.
    """
    # 1) Build the ORIGINAL STFT once (exact same geometry as prepare())
    S = librosa.stft(
        y=suite._audio,
        n_fft=suite._n_fft,
        hop_length=suite._hop_length,
        win_length=suite._win_length,
        window=suite._window_array,
        center=True,
    )

    # 2) Run all three pipelines (no ISTFT)
    H_ours, P_ours = suite._own_hpss_core_pipeline()
    H_lib_bin, P_lib_bin = suite._librosa_hpss_core_pipeline_binary()
    H_lib_soft, P_lib_soft = suite._librosa_hpss_core_pipeline_softmask()

    # 3) Optional: make binary masks transparent by NaN-ing exact zeros
    if make_transparent_binary:
        H_ours = _complex_zeros_to_nan(H_ours)
        P_ours = _complex_zeros_to_nan(P_ours)
        H_lib_bin = _complex_zeros_to_nan(H_lib_bin)
        P_lib_bin = _complex_zeros_to_nan(P_lib_bin)
        # Soft masks are not strictly binary, so we leave them as-is

    # 4) Configure WaveScope with a global reference tied to ORIGINAL
    scope = WaveScope(LOGGER)
    scope.db_reference_set_from_stft(S)
    scope.render_options_set(
        top_db=80.0,
        cmap="magma",
        use_global_ref=True,
        sample_rate=suite._sample_rate,
        hop_length=suite._hop_length,
        n_fft=suite._n_fft,
    )

    # Reuse the Original plot across pages
    orig_plot = scope.stft_plot_prepare(S, title="Original STFT (dB, ref=global max)")

    # Page 1 — Our binary HPSS
    page1 = [
        orig_plot,
        scope.stft_plot_prepare(H_ours, title="Harmonic — Ours (Binary)"),
        scope.stft_plot_prepare(P_ours, title="Percussive — Ours (Binary)"),
    ]
    scope.plot_page_add(page1, page_title="Page 1/3 — Ours (Binary Masks)")

    # Page 2 — Librosa binary HPSS
    page2 = [
        orig_plot,
        scope.stft_plot_prepare(H_lib_bin, title="Harmonic — Librosa (Binary)"),
        scope.stft_plot_prepare(P_lib_bin, title="Percussive — Librosa (Binary)"),
    ]
    scope.plot_page_add(page2, page_title="Page 2/3 — Librosa (Binary Masks)")

    # Page 3 — Librosa soft-mask HPSS
    page3 = [
        orig_plot,
        scope.stft_plot_prepare(H_lib_soft, title="Harmonic — Librosa (Soft Mask)"),
        scope.stft_plot_prepare(P_lib_soft, title="Percussive — Librosa (Soft Mask)"),
    ]
    scope.plot_page_add(page3, page_title="Page 3/3 — Librosa (Soft Masks)")

    # 5) Show
    scope.plot_pages_show(main_title="HPSS — Fair Core Pipeline Comparison")


if __name__ == "__main__":
    logger = LOGGER
    suite = HPSSBenchmarkSuite(logger)
    suite.prepare()
    visualize_hpss_suite(suite)
