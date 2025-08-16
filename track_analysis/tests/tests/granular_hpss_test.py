from dataclasses import dataclass
from typing import Tuple, Dict, Optional

import librosa
import numpy as np
from scipy.ndimage import median_filter

from track_analysis.components.track_analysis.doctor.doctor import Doctor
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.tests.constants import LOGGER, TEST_PATH

# =========================
# Interpretable metrics utils
# =========================

@dataclass
class Severity:
    level: str   # "OK", "LOW", "MEDIUM", "HIGH"
    note: str = ""

def _abs_if_complex(x: np.ndarray) -> np.ndarray:
    return np.abs(x) if np.iscomplexobj(x) else x

def _snr_db(ref: np.ndarray, err: np.ndarray) -> float:
    num = float(np.sum(ref * ref))
    den = float(np.sum(err * err)) + 1e-30
    return 10.0 * np.log10(num / den)

def _spectral_convergence(ref: np.ndarray, diff: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref)) + 1e-30
    return float(np.linalg.norm(diff) / denom)

def _phase_error_deg(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if not (np.iscomplexobj(a) and np.iscomplexobj(b)):
        return None
    ma = np.abs(a); mb = np.abs(b)
    mask = (ma > 1e-8) & (mb > 1e-8)
    if not np.any(mask):
        return None
    dphi = np.angle(a[mask]) - np.angle(b[mask])
    dphi = (dphi + np.pi) % (2*np.pi) - np.pi  # wrap to [-pi, pi]
    return float(np.mean(np.abs(dphi)) * 180.0 / np.pi)

def _percentiles(x: np.ndarray, q=(50, 90, 95, 99, 99.9)) -> Dict[float, float]:
    vals = np.percentile(x, q, method="linear")
    return {float(k): float(v) for k, v in zip(q, vals)}

def _band_indices(n_freq: int, sample_rate: int, frame_size_samples: int,
                  splits_hz=(200, 2000)) -> Dict[str, np.ndarray]:
    hz_per_bin = sample_rate / float(frame_size_samples)
    split_bins = [int(round(s / hz_per_bin)) for s in splits_hz]
    low = np.arange(0, min(split_bins[0], n_freq))
    mid = np.arange(min(split_bins[0], n_freq), min(split_bins[1], n_freq))
    high = np.arange(min(split_bins[1], n_freq), n_freq)
    return {"low": low, "mid": mid, "high": high}

def _band_stats(abs_err: np.ndarray, bands: Dict[str, np.ndarray]) -> Dict[str, float]:
    stats = {}
    for name, idx in bands.items():
        stats[name] = float(np.mean(abs_err[idx, :])) if idx.size else float("nan")
    return stats

def _severity_from_metrics(snr_db: float, rel_mae: float, sc: float, p99: float) -> Severity:
    flags = 0
    if snr_db < 35: flags += 1
    if rel_mae > 0.01: flags += 1
    if sc > 0.05: flags += 1
    if p99 > 5e-3: flags += 1
    if flags == 0:  return Severity("OK")
    if flags == 1:  return Severity("LOW")
    if flags == 2:  return Severity("MEDIUM")
    return Severity("HIGH")

# =========================
# Interpretable comparators
# =========================

def compare_spectrograms_interpretable(
        a: np.ndarray,
        b: np.ndarray,
        *,
        sample_rate: Optional[int] = None,
        frame_size_samples: Optional[int] = None,
        treat_as: str = "power",  # "power" | "magnitude" | "db" | "complex"
        tolerance_rmse: float = 1e-5
) -> Tuple[bool, str]:
    if a.shape != b.shape:
        return False, f"Shape mismatch: A={a.shape}, B={b.shape}"

    if treat_as == "complex":
        Amag = np.abs(a); Bmag = np.abs(b)
        C, D = Amag, Bmag
    elif treat_as == "db":
        C, D = a, b
    else:
        C = _abs_if_complex(a); D = _abs_if_complex(b)

    if not np.all(np.isfinite(C)) or not np.all(np.isfinite(D)):
        return False, "Non-finite values encountered."

    diff = C - D
    abs_err = np.abs(diff)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(abs_err))
    maxabs = float(np.max(abs_err))
    denom = np.mean(np.abs(C)) + 1e-30
    rel_mae = float(mae / denom)

    snr = _snr_db(C, diff)
    sc  = _spectral_convergence(C, diff)
    pct = _percentiles(abs_err, (50, 90, 95, 99, 99.9))

    phase_deg = None
    if treat_as == "complex":
        phase_deg = _phase_error_deg(a, b)

    band_str = ""
    if sample_rate is not None and frame_size_samples is not None and C.ndim == 2:
        bands = _band_indices(C.shape[0], sample_rate, frame_size_samples)
        band_means = _band_stats(abs_err, bands)
        band_str = f" | band MAE (L/M/H): {band_means['low']:.3e}/{band_means['mid']:.3e}/{band_means['high']:.3e}"

    sev = _severity_from_metrics(snr, rel_mae, sc, pct[99.0])

    parts = [
        f"SNR={snr:5.1f}dB", f"SC={sc:.3f}", f"MAE={mae:.3e}",
        f"RelMAE={rel_mae*100:.2f}%", f"RMSE={rmse:.3e}", f"Max={maxabs:.3e}",
        f"P50={pct[50.0]:.3e}", f"P95={pct[95.0]:.3e}", f"P99={pct[99.0]:.3e}",
    ]
    if phase_deg is not None:
        parts.append(f"Δφ≈{phase_deg:.1f}°")
    if band_str:
        parts.append(band_str)

    is_ok = rmse < tolerance_rmse or sev.level in ("OK", "LOW")
    reason = f"[{sev.level}] " + " | ".join(parts)
    return is_ok, reason

def compare_decomposition_interpretable(
        ours: Tuple[np.ndarray, np.ndarray],
        lib: Tuple[np.ndarray, np.ndarray],
        original_stft: np.ndarray,
        *,
        power_exponent: float = 2.0,
        tolerance_rmse: float = 1e-5
) -> Tuple[bool, str]:
    H1, P1 = ours
    H2, P2 = lib
    if H1.shape != H2.shape or P1.shape != P2.shape:
        return False, f"Shape mismatch: ours {H1.shape}/{P1.shape}, ref {H2.shape}/{P2.shape}"

    h1 = np.abs(H1); p1 = np.abs(P1)
    h2 = np.abs(H2); p2 = np.abs(P2)

    label1 = (h1 >= p1).astype(np.uint8)
    label2 = (h2 >= p2).astype(np.uint8)
    agree = float(np.mean(label1 == label2))

    inter_h = float(np.sum((label1 == 1) & (label2 == 1)))
    union_h = float(np.sum((label1 == 1) | (label2 == 1))) + 1e-30
    iou_h = inter_h / union_h

    inter_p = float(np.sum((label1 == 0) & (label2 == 0)))
    union_p = float(np.sum((label1 == 0) | (label2 == 0))) + 1e-30
    iou_p = inter_p / union_p

    orig_pow = np.abs(original_stft) ** power_exponent
    ours_pow = h1**power_exponent + p1**power_exponent
    lib_pow  = h2**power_exponent + p2**power_exponent

    sum_o = float(np.sum(orig_pow)) + 1e-30
    sum_ours = float(np.sum(ours_pow))
    sum_lib  = float(np.sum(lib_pow))

    cons_ours = (sum_ours / sum_o) - 1.0
    cons_lib  = (sum_lib  / sum_o) - 1.0

    frac_h_ours = float(np.sum(h1**power_exponent) / (sum_ours + 1e-30))
    frac_p_ours = 1.0 - frac_h_ours
    frac_h_lib  = float(np.sum(h2**power_exponent) / (sum_lib + 1e-30))
    frac_p_lib  = 1.0 - frac_h_lib

    ok_h, why_h = compare_spectrograms_interpretable(h1, h2, treat_as="magnitude", tolerance_rmse=tolerance_rmse)
    ok_p, why_p = compare_spectrograms_interpretable(p1, p2, treat_as="magnitude", tolerance_rmse=tolerance_rmse)

    sev_agree = "OK" if agree >= 0.98 else ("LOW" if agree >= 0.95 else ("MEDIUM" if agree >= 0.90 else "HIGH"))
    sev_cons  = "OK" if abs(cons_ours) <= 0.01 else ("LOW" if abs(cons_ours) <= 0.02 else ("MEDIUM" if abs(cons_ours) <= 0.05 else "HIGH"))

    headline = (
        f"[AGREE:{sev_agree}] agree={agree*100:.2f}% | IoU(H)={iou_h*100:.2f}% IoU(P)={iou_p*100:.2f}%  "
        f"[ENERGY:{sev_cons}] oursΔ={cons_ours*100:.2f}% libΔ={cons_lib*100:.2f}%  "
        f"ours H/P={frac_h_ours:.3f}/{frac_p_ours:.3f}  lib H/P={frac_h_lib:.3f}/{frac_p_lib:.3f}"
    )

    ok = ok_h and ok_p and (agree >= 0.95) and (abs(cons_ours) <= 0.02)
    reason = headline + f"  ||  H: {why_h}  ||  P: {why_p}"
    return ok, reason

# =========================
# 1) Setup & parameter management
# =========================

class HpssDoctorSetup:
    """
    Prepares data and parameters for HPSS diagnosis.
    """
    def __init__(self):
        self.logger = LOGGER
        self.wave_core = WaveCore(self.logger)
        self.audio, self.sample_rate = self._load_audio()

        self._prepare()

    def _load_audio(self) -> Tuple[np.ndarray, int]:
        """Loads the test audio file."""
        return self.wave_core.file_read(
            TEST_PATH, output_sample_rate=22050, convert_to_mono=True, output_dtype=np.float32
        )

    def _prepare(self):
        """Define and calculate all necessary STFT and HPSS parameters."""
        # Common parameters
        self.power_exponent = 2.0
        self.margin = (1.0, 6.0)

        self.logger.info("Pre-computing initial spectrograms for diagnosis...", separator="HpssDoctorSetup")
        # Your STFT (center=True internally)
        self.our_stft, frame_size, hop_size = self.wave_core.stft_compute(
            self.audio, self.sample_rate,
            overlap_factor=0.25,
            frame_size_ms=93,
            window_func=np.hanning,
        )
        # Librosa STFT — EXACTLY match your settings
        self.librosa_stft = librosa.stft(
            y=self.audio,
            n_fft=frame_size,
            hop_length=hop_size,
            win_length=frame_size,
            window=np.hanning(frame_size),  # same window array
            center=True,                    # match your center=True
        )

        # Kernel sizes
        frames_per_second = self.sample_rate / float(hop_size)
        hertz_per_bin = self.sample_rate / float(frame_size)
        median_filter_harmonic_time_s = 0.75
        median_filter_percussive_band_hz = 400.0
        h_kernel_raw = int(round(median_filter_harmonic_time_s * frames_per_second))
        p_kernel_raw = int(round(median_filter_percussive_band_hz / hertz_per_bin))
        self.harmonic_kernel = self._ensure_min3_then_odd(h_kernel_raw)
        self.percussive_kernel = self._ensure_min3_then_odd(p_kernel_raw)
        self.frame_size_samples = frame_size
        self.hop_length = hop_size
        self.num_bins = 2048

    @staticmethod
    def _ensure_min3_then_odd(v: int) -> int:
        v = v if v >= 3 else 3
        return v if (v % 2 == 1) else (v + 1)

# =========================
# 2) Main diagnosis script
# =========================

if __name__ == "__main__":
    logger = LOGGER
    doctor = Doctor(logger)

    # Initialize the setup helper to prepare all data
    setup = HpssDoctorSetup()

    # --- WARMUP & shared reps (aligned across both paths) ---
    logger.info("Running a warmup call to trigger Numba JIT compilation...", separator="TestRunner")

    our_power_spec   = setup.wave_core.spectrogram_power_compute(setup.our_stft, exponent=setup.power_exponent)
    librosa_power_spec = np.abs(setup.librosa_stft) ** setup.power_exponent

    # SAME dB reference for both:
    our_db_spec     = setup.wave_core.power_to_db_convert(our_power_spec, ref=np.max)
    librosa_db_spec = librosa.power_to_db(librosa_power_spec, ref=np.max)

    def warmup_our_median_filter_db():
        return setup.wave_core.median_filter_compute_harmonic_and_percussive(
            our_db_spec, setup.sample_rate,
            frame_size_samples=setup.frame_size_samples, hop_size_samples=setup.hop_length,
            harmonic_kernel_frames=setup.harmonic_kernel, percussive_kernel_bins=setup.percussive_kernel,
            return_power=False,  # dB out
            num_bins=setup.num_bins
        )

    def warmup_librosa_median_filter_db():
        Hdb = median_filter(librosa_db_spec, size=(1, setup.harmonic_kernel), mode="reflect")
        Pdb = median_filter(librosa_db_spec, size=(setup.percussive_kernel, 1), mode="reflect")
        return Hdb, Pdb

    _ = warmup_our_median_filter_db()
    _ = warmup_librosa_median_filter_db()
    logger.info("Warmup complete.", separator="TestRunner")

    # --- Define granular steps ---
    logger.info("Defining granular steps for HPSS diagnosis...", separator="TestRunner")

    # STEP 1: STFT Calculation (complex check incl. phase)
    step1 = Doctor.preparation_algorithm_step_create(
        step_name="Step 1: STFT Calculation",
        to_diagnose_funcs=[lambda: setup.our_stft],
        reference_funcs=[lambda: setup.librosa_stft],
        accuracy_func=lambda A, B: compare_spectrograms_interpretable(
            A, B,
            sample_rate=setup.sample_rate,
            frame_size_samples=setup.frame_size_samples,
            treat_as="complex",
            tolerance_rmse=1e-6,
        ),
    )

    # STEP 2: Power Spectrogram Calculation
    step2 = Doctor.preparation_algorithm_step_create(
        step_name="Step 2: Power Spectrogram",
        to_diagnose_funcs=[lambda: our_power_spec],
        reference_funcs=[lambda: librosa_power_spec],
        accuracy_func=lambda A, B: compare_spectrograms_interpretable(
            A, B,
            treat_as="power",
            tolerance_rmse=1e-6,
        ),
    )

    # STEP 3: Power to dB Conversion (same ref)
    step3 = Doctor.preparation_algorithm_step_create(
        step_name="Step 3: dB Conversion",
        to_diagnose_funcs=[lambda: our_db_spec],
        reference_funcs=[lambda: librosa_db_spec],
        accuracy_func=lambda A, B: compare_spectrograms_interpretable(
            A, B,
            treat_as="db",
            tolerance_rmse=1e-5,
        ),
    )

    # STEP 4: Median Filtering (compare in dB on both sides)
    def run_our_median_filter_db():
        return setup.wave_core.median_filter_compute_harmonic_and_percussive(
            our_db_spec, setup.sample_rate,
            frame_size_samples=setup.frame_size_samples, hop_size_samples=setup.hop_length,
            harmonic_kernel_frames=setup.harmonic_kernel, percussive_kernel_bins=setup.percussive_kernel,
            return_power=False,
            num_bins=setup.num_bins
        )

    def run_librosa_median_filter_db():
        Hdb = median_filter(librosa_db_spec, size=(1, setup.harmonic_kernel), mode="reflect")
        Pdb = median_filter(librosa_db_spec, size=(setup.percussive_kernel, 1), mode="reflect")
        return Hdb, Pdb

    def acc_step4(our_pair_db, lib_pair_db):
        ok_h, why_h = compare_spectrograms_interpretable(
            our_pair_db[0], lib_pair_db[0],
            sample_rate=setup.sample_rate,
            frame_size_samples=setup.frame_size_samples,
            treat_as="db",
            tolerance_rmse=1e-3,
        )
        ok_p, why_p = compare_spectrograms_interpretable(
            our_pair_db[1], lib_pair_db[1],
            sample_rate=setup.sample_rate,
            frame_size_samples=setup.frame_size_samples,
            treat_as="db",
            tolerance_rmse=1e-3,
        )
        return (ok_h and ok_p), f"H: {why_h} || P: {why_p}"

    step4 = Doctor.preparation_algorithm_step_create(
        step_name="Step 4: Median Filtering (dB)",
        to_diagnose_funcs=[run_our_median_filter_db],
        reference_funcs=[run_librosa_median_filter_db],
        accuracy_func=acc_step4
    )

    # STEP 5: Masking & Decomposition — YOUR BINARY vs LIBROSA BINARY
    our_Hdb, our_Pdb = run_our_median_filter_db()
    lib_Hdb, lib_Pdb = run_librosa_median_filter_db()

    # Convert dB -> power for margin-based masks
    our_Hpow = 10.0 ** (our_Hdb / 10.0)
    our_Ppow = 10.0 ** (our_Pdb / 10.0)
    lib_Hpow = 10.0 ** (lib_Hdb / 10.0)
    lib_Ppow = 10.0 ** (lib_Pdb / 10.0)

    def run_our_decomposition_binary():
        return setup.wave_core.hpss_decompose(
            original_stft=setup.our_stft,
            harmonic_power=our_Hpow,
            percussive_power=our_Ppow,
            harmonic_margin=setup.margin[0],
            percussive_margin=setup.margin[1],
        )

    def run_librosa_decomposition_binary():
        # Build binary masks using the SAME margin rules:
        h_mask = (lib_Hpow >= (setup.margin[0] ** 2) * lib_Ppow)
        # percussive only where not already harmonic
        p_mask = (lib_Ppow >= (setup.margin[1] ** 2) * lib_Hpow) & (~h_mask)
        h_mask = h_mask.astype(np.float32)
        p_mask = p_mask.astype(np.float32)
        return (setup.librosa_stft * h_mask, setup.librosa_stft * p_mask)

    def acc_step5(our_hp, lib_hp):
        return compare_decomposition_interpretable(
            our_hp, lib_hp, setup.our_stft,
            power_exponent=setup.power_exponent,
            tolerance_rmse=1e-4
        )

    step5 = Doctor.preparation_algorithm_step_create(
        step_name="Step 5: Masking & Decomposition (binary vs binary)",
        to_diagnose_funcs=[run_our_decomposition_binary],
        reference_funcs=[run_librosa_decomposition_binary],
        accuracy_func=acc_step5,
    )

    # --- Run the Diagnosis ---
    logger.info("\nAdding all granular steps to the Doctor...", separator="TestRunner")
    doctor.preparation_algorithm_steps_add([step1, step2, step3, step4, step5])

    logger.info("\n--- Running Granular HPSS Comprehensive Diagnosis ---", separator="TestRunner")
    doctor.diagnosis_comprehensive_report_log()
