from typing import Optional, Dict, Any, Tuple
import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.wave_scope.model.plot_data import PlotData
from track_analysis.components.track_analysis.wave_scope.plot_navigator import PlotNavigator


class WaveScope:
    """High-level API for visualizing audio."""
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._plot_pages = []

        self._top_db: float = 80.0
        self._amin: float = 1e-10
        self._cmap: str = "magma"
        self._use_global_ref: bool = True
        self._db_ref: Optional[float] = None

        self._sample_rate: Optional[int] = None
        self._hop_length: Optional[int] = None
        self._n_fft: Optional[int] = None

        self._logger.trace("Successfully initialized.", separator=self.__class__.__name__)

    # ------------------------------
    # Configuration
    # ------------------------------

    def render_options_set(
            self,
            *,
            top_db: Optional[float] = None,
            amin: Optional[float] = None,
            cmap: Optional[str] = None,
            use_global_ref: Optional[bool] = None,
            sample_rate: Optional[int] = None,
            hop_length: Optional[int] = None,
            n_fft: Optional[int] = None,
    ) -> None:
        """Configure plotting behavior; all params optional."""
        if top_db is not None:
            self._top_db = float(top_db)
        if amin is not None:
            self._amin = float(amin)
        if cmap is not None:
            self._cmap = str(cmap)
        if use_global_ref is not None:
            self._use_global_ref = bool(use_global_ref)
        if sample_rate is not None:
            self._sample_rate = int(sample_rate)
        if hop_length is not None:
            self._hop_length = int(hop_length)
        if n_fft is not None:
            self._n_fft = int(n_fft)

    def db_reference_set_from_stft(self, stft: np.ndarray) -> None:
        """Set a shared 0 dB amplitude reference from the original (unmasked) STFT."""
        mag = np.abs(stft)
        ref = float(np.max(mag)) if mag.size else 1.0
        if ref <= 0.0:
            ref = 1.0
        self._db_ref = ref
        self._logger.debug(f"Global dB reference set to {self._db_ref:.6g}", separator=self.__class__.__name__)

    def db_reference_clear(self) -> None:
        """Clear the shared 0 dB reference."""
        self._db_ref = None

    def plot_settings_get(self) -> Dict[str, Any]:
        """Optional: expose current settings without requiring client-side construction."""
        return {
            "top_db": self._top_db,
            "amin": self._amin,
            "cmap": self._cmap,
            "use_global_ref": self._use_global_ref,
            "db_ref": self._db_ref,
            "sample_rate": self._sample_rate,
            "hop_length": self._hop_length,
            "n_fft": self._n_fft,
        }

    # ------------------------------
    # Page composition and navigation
    # ------------------------------

    def plot_page_add(self, plots: list[PlotData], page_title: str) -> None:
        self._plot_pages.append({"plots": plots, "title": page_title})

    def plot_pages_show(self, main_title: str = "Interactive Plot Comparison") -> None:
        if not self._plot_pages:
            self._logger.debug("No plot pages to show.")
            return
        navigator = PlotNavigator(self._plot_pages, main_title)
        navigator.show()
        self._plot_pages = []

    # ------------------------------
    # Plot preparation
    # ------------------------------

    # noinspection t
    def stft_plot_prepare(
            self,
            raw_stft_matrix: np.ndarray,
            title: str = "STFT Magnitude Spectrogram",
            cmap: Optional[str] = None,
            db_ref: Optional[float] = None,
            top_db: Optional[float] = None,
    ) -> PlotData:
        """
        Prepare a dB-scaled spectrogram with consistent reference and range.
        - If db_ref is provided, use it.
        - Else if global ref is enabled and set, reuse it.
        - Else fall back to per-image max.
        Also auto-computes seconds/Hz extent when sr/hop/n_fft are set.
        """
        if cmap is None:
            cmap = self._cmap
        if top_db is None:
            top_db = self._top_db

        mag = np.abs(raw_stft_matrix)

        ref = db_ref
        if ref is None and self._use_global_ref and self._db_ref is not None:
            ref = self._db_ref
        if ref is None:
            ref = float(np.max(mag)) if mag.size else 1.0
            if ref <= 0.0:
                ref = 1.0

        db = self._amplitude_to_db(mag, ref=ref, top_db=top_db, amin=self._amin)
        xlabel, ylabel, extent = self._spectrogram_labels_and_extent_get(db)

        return PlotData(
            data=db,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label="Magnitude (dB)",
            cmap=cmap,
            extent=extent,
            interpolation="nearest",
            mask_nan_transparent=True,
            vmin=None,
            vmax=None,
        )

    # noinspection t
    def filtered_power_spectrogram_plot_prepare(
            self,
            power_spectrogram: np.ndarray,
            title: str = "Filtered Spectrogram",
            cmap: Optional[str] = None,
    ) -> PlotData:
        """Prepare a power-spectrogram view using the same reference and range policy."""
        if cmap is None:
            cmap = self._cmap

        # Convert power->amplitude and reuse the same amplitude-to-dB path
        amp = np.sqrt(np.maximum(power_spectrogram, 0.0))
        ref = None
        if self._use_global_ref and self._db_ref is not None:
            ref = self._db_ref
        if ref is None:
            ref = float(np.max(amp)) if amp.size else 1.0
            if ref <= 0.0:
                ref = 1.0

        db = self._amplitude_to_db(amp, ref=ref, top_db=self._top_db, amin=self._amin)
        xlabel, ylabel, extent = self._spectrogram_labels_and_extent_get(db)

        return PlotData(
            data=db,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label="Power (dB)",
            cmap=cmap,
            extent=extent,
            interpolation="nearest",
            mask_nan_transparent=True,
            vmin=None,
            vmax=None,
        )

    def filtered_power_db_spectrogram_plot_prepare(
            self,
            power_db: np.ndarray,
            title: str = "Filtered Spectrogram (dB)",
            cmap: Optional[str] = None,
    ) -> PlotData:
        """Prepare a spectrogram view when input is already in 10*log10(power) dB."""
        if cmap is None:
            cmap = self._cmap

        db = np.asarray(power_db, dtype=np.float32)

        # Optional dynamic range limiting, mirroring top_dB behavior
        if self._top_db is not None:
            if db.size:
                max_db = float(np.nanmax(db))
                db = np.maximum(db, max_db - self._top_db)

        xlabel, ylabel, extent = self._spectrogram_labels_and_extent_get(db)

        return PlotData(
            data=db,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label="Power (dB)",
            cmap=cmap,
            extent=extent,
            interpolation="nearest",
            mask_nan_transparent=True,
            vmin=None,
            vmax=None,
        )


    # ------------------------------
    # Internals
    # ------------------------------

    def _spectrogram_labels_and_extent_get(self, db: np.ndarray) -> tuple[str, str, Tuple[float, float, float, float] | None]:
        xlabel = "Time (Frames)"
        ylabel = "Frequency (Bins)"
        extent: Optional[Tuple[float, float, float, float]] = None

        if self._sample_rate and self._hop_length and self._n_fft:
            xlabel = "Time (s)"
            ylabel = "Frequency (Hz)"
            extent = self._extent_seconds_hz_compute(db.shape) # type: ignore

        return xlabel, ylabel, extent

    @staticmethod
    def _amplitude_to_db(magnitude: np.ndarray, *, ref: float, top_db: float, amin: float) -> np.ndarray:
        """20*log10(max(magnitude, amin)/ref), clipped to [-top_db, 0]."""
        safe = np.maximum(magnitude, amin)
        db = 20.0 * np.log10(safe / ref)
        return np.clip(db, -float(top_db), 0.0)

    def _extent_seconds_hz_compute(self, shape: Tuple[int, int]) -> Tuple[float, float, float, float]:
        """
        Compute (xmin, xmax, ymin, ymax) for imshow in seconds/Hz.
        - Time: frames * hop_length / sr  (x from 0 to last frame start)
        - Freq: 0 .. sr/2 (y in Hz for one-sided STFT with n_fft)
        This pairs with origin='lower'.
        """
        n_bins, n_frames = shape
        sr = float(self._sample_rate)
        hop = float(self._hop_length)

        # Right edge at the start of the last frame (simple, consistent)
        t_max = (max(n_frames - 1, 0)) * (hop / sr)

        # Nyquist for the top (librosa.fft_frequencies ends at sr/2 for centers)
        f_max = 0.5 * sr

        return (0.0, t_max, 0.0, f_max)
