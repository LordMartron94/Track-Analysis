import numpy as np
from scipy.ndimage import median_filter

from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.tests.constants import LOGGER, TEST_PATH
from track_analysis.tests.utils import MedianFilterDiagnostics


# -------- Helpers --------

def _rand_spec(shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape).astype(np.float32)

def _tolerance(x_db: np.ndarray, num_bins: int) -> float:
    # Quantization step in the same domain used by WaveCore (dB)
    x_min = float(np.min(x_db))
    x_max = float(np.max(x_db))
    if x_max == x_min:
        return 1e-8
    return (x_max - x_min) / (num_bins - 1)

def _ref_harm_db(S_db: np.ndarray, k: int) -> np.ndarray:
    # Horizontal/time median in dB domain
    return median_filter(S_db, size=(1, k), mode='reflect')

def _ref_perc_db(S_db: np.ndarray, k: int) -> np.ndarray:
    # Vertical/frequency median in dB domain
    return median_filter(S_db, size=(k, 1), mode='reflect')


# -------- Unit tests using the public API --------

def test_1d_lines_via_api():
    wc = WaveCore(LOGGER)
    num_bins = 4096

    # Horizontal over a single row (1 x N)
    for k in (3, 5, 31):
        x = np.array([[0, 1, 2, 3, 4]], dtype=np.float32)
        x_db = wc.power_to_db_convert(np.maximum(1e-6, x))  # make non-negative for dB
        mine_h = wc.median_filter_compute_harmonic(
            x_db, audio_sample_rate=22050, hop_size_samples=512,
            harmonic_kernel_frames=k, return_power=False, num_bins=num_bins
        )
        ref_h = _ref_harm_db(x_db, k)
        tol = _tolerance(x_db, num_bins)
        assert np.allclose(mine_h, ref_h, atol=tol)

    # Vertical over a single column (N x 1)
    for k in (3, 5, 31):
        x = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
        x_db = wc.power_to_db_convert(np.maximum(1e-6, x))
        mine_v = wc.median_filter_compute_percussive(
            x_db, audio_sample_rate=22050, frame_size_samples=2048,
            percussive_kernel_bins=k, return_power=False, num_bins=num_bins
        )
        ref_v = _ref_perc_db(x_db, k)
        tol = _tolerance(x_db, num_bins)
        assert np.allclose(mine_v, ref_v, atol=tol)


def test_2d_horizontal():
    wc = WaveCore(LOGGER)
    num_bins = 4096
    S = _rand_spec((128, 256))
    # Build a power-like non-negative array then go to dB
    P = np.abs(S).astype(np.float32)
    S_db = wc.power_to_db_convert(np.maximum(1e-12, P))
    k = 31

    mine = wc.median_filter_compute_harmonic(
        S_db, audio_sample_rate=22050, hop_size_samples=512,
        harmonic_kernel_frames=k, return_power=False, num_bins=num_bins
    )
    ref = _ref_harm_db(S_db, k)
    tol = _tolerance(S_db, num_bins)
    assert np.allclose(mine, ref, atol=tol), "Horizontal mismatch"


def test_2d_vertical():
    wc = WaveCore(LOGGER)
    num_bins = 4096
    S = _rand_spec((128, 256))
    P = np.abs(S).astype(np.float32)
    S_db = wc.power_to_db_convert(np.maximum(1e-12, P))
    k = 31

    mine = wc.median_filter_compute_percussive(
        S_db, audio_sample_rate=22050, frame_size_samples=2048,
        percussive_kernel_bins=k, return_power=False, num_bins=num_bins
    )
    ref = _ref_perc_db(S_db, k)
    tol = _tolerance(S_db, num_bins)
    assert np.allclose(mine, ref, atol=tol), "Vertical mismatch"


def test_2d_both_composed():
    wc = WaveCore(LOGGER)
    num_bins = 4096
    S = _rand_spec((64, 96))
    P = np.abs(S).astype(np.float32)
    S_db = wc.power_to_db_convert(np.maximum(1e-12, P))
    k = 31

    mine_h, mine_v = wc.median_filter_compute_harmonic_and_percussive(
        S_db, audio_sample_rate=22050, frame_size_samples=2048, hop_size_samples=512,
        harmonic_kernel_frames=k, percussive_kernel_bins=k, return_power=False, num_bins=num_bins
    )
    ref_h = _ref_harm_db(S_db, k)
    ref_v = _ref_perc_db(S_db, k)
    tol = _tolerance(S_db, num_bins)
    assert np.allclose(mine_h, ref_h, atol=tol), "Horizontal axis mismatch"
    assert np.allclose(mine_v, ref_v, atol=tol), "Vertical axis mismatch"


def test_singleton_dims():
    wc = WaveCore(LOGGER)
    num_bins = 4096
    k = 5

    # 1 x N
    S1 = np.array([[1, 2, 3, 4]], dtype=np.float32)
    P1 = np.abs(S1)
    S1_db = wc.power_to_db_convert(np.maximum(1e-12, P1))
    mine_h = wc.median_filter_compute_harmonic(
        S1_db, audio_sample_rate=22050, hop_size_samples=512,
        harmonic_kernel_frames=k, return_power=False, num_bins=num_bins
    )
    ref_h = _ref_harm_db(S1_db, k)
    tol1 = _tolerance(S1_db, num_bins)
    assert np.allclose(mine_h, ref_h, atol=tol1)

    # N x 1
    S2 = np.array([[1], [2], [3], [4]], dtype=np.float32)
    P2 = np.abs(S2)
    S2_db = wc.power_to_db_convert(np.maximum(1e-12, P2))
    mine_v = wc.median_filter_compute_percussive(
        S2_db, audio_sample_rate=22050, frame_size_samples=2048,
        percussive_kernel_bins=k, return_power=False, num_bins=num_bins
    )
    ref_v = _ref_perc_db(S2_db, k)
    tol2 = _tolerance(S2_db, num_bins)
    assert np.allclose(mine_v, ref_v, atol=tol2)


# -------- Optional end-to-end diagnostic (main) --------

if __name__ == "__main__":
    logger = LOGGER
    audio_path = TEST_PATH
    wavecore = WaveCore(logger)

    # Read → STFT → power → dB
    samples, sample_rate = wavecore.file_read(audio_path)
    stft, frame_size, hop_size = wavecore.stft_compute(samples, sample_rate)
    power_spec = wavecore.spectrogram_power_compute(stft)
    power_db = wavecore.power_to_db_convert(np.maximum(1e-12, power_spec))

    # WaveCore medians (return dB for direct comparison)
    harm_wc, perc_wc = wavecore.median_filter_compute_harmonic_and_percussive(
        power_db_spectrogram=power_db,
        audio_sample_rate=sample_rate,
        frame_size_samples=frame_size,
        hop_size_samples=hop_size,
        harmonic_kernel_frames=31,
        percussive_kernel_bins=31,
        return_power=False,
        num_bins=4096,
    )

    # Reference: SciPy median on the same dB spectrogram
    harm_ref = _ref_harm_db(power_db, 31)
    perc_ref = _ref_perc_db(power_db, 31)

    tol = _tolerance(power_db, 4096)
    assert np.allclose(harm_wc, harm_ref, atol=tol)
    assert np.allclose(perc_wc, perc_ref, atol=tol)

    # Diagnostics (optional)
    diag = MedianFilterDiagnostics(LOGGER, axis_labels=("freq", "time"))
    diag.compare("Harmonic (horizontal)", harm_wc, harm_ref, kernel_h=31, kernel_v=31)
    diag.compare("Percussive (vertical)", perc_wc, perc_ref, kernel_h=31, kernel_v=31)

    LOGGER.info("All median-filter tests passed (WaveCore API).", separator="BenchmarkTests")

    db_min = float(np.min(power_db))
    db_max = float(np.max(power_db))
    bins   = 4096

    # Theoretical quantization step size
    step = (db_max - db_min) / (bins - 1)

    # Grab MaxAbs from your diagnostic object or recompute here
    max_abs_err_harm = np.max(np.abs(harm_wc - harm_ref))

    # Verify it's within ~0.002 dB of the expected bin size
    assert abs(max_abs_err_harm - step) < 0.002, (
        f"MaxAbs harmonic error {max_abs_err_harm:.6f} deviates from quantization step {step:.6f}"
    )

    max_abs_err_perc = np.max(np.abs(perc_wc - perc_ref))
    assert abs(max_abs_err_perc - step) < 0.002, (
        f"MaxAbs percussive error {max_abs_err_perc:.6f} deviates from quantization step {step:.6f}"
    )

