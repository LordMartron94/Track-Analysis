import os
from pathlib import Path
from typing import Any

import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.doctor.doctor import Doctor
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.tests.constants import PROFILE_PATH, TEST_PATH, LOGGER


# --- a tiny logger that is safe to construct inside the child process -----------
class _NullLog:
    def trace(self, *_: Any, **__: Any): ...
    def info(self,  *_: Any, **__: Any): ...
    def warning(self, *_: Any, **__: Any): ...


# --- minimal callable that only carries arrays + scalars ------------------------
class _MedianROI:
    """Pickle-safe ROI: only data, no loggers, no WaveCore instance."""
    __slots__ = ("power_db", "sample_rate", "frame_size", "hop_size")

    def __init__(self, power_db: np.ndarray, sample_rate: int, frame_size: int, hop_size: int):
        # enforce a compact, predictable payload
        self.power_db = np.ascontiguousarray(power_db, dtype=np.float32)
        self.sample_rate = int(sample_rate)
        self.frame_size = int(frame_size)
        self.hop_size = int(hop_size)

    # cloudpickle will serialize this top-level class & slots cleanly
    def __call__(self) -> None:
        # Recreate WaveCore locally (no logger locks carried across processes)
        wc = WaveCore(_NullLog())
        wc.median_filter_compute_harmonic_and_percussive(
            power_db_spectrogram=self.power_db,
            audio_sample_rate=self.sample_rate,
            frame_size_samples=self.frame_size,
            hop_size_samples=self.hop_size,
            return_power=True,
            num_bins=2048,
        )


def _prepare_inputs(logger: HoornLogger):
    """Do all heavy I/O/FFT work once in the parent; return compact data."""
    wc = WaveCore(logger)
    # Force a stable, compact dtype up front (keeps the pickled payload small)
    audio, sr = wc.file_read(TEST_PATH, output_sample_rate=22050, convert_to_mono=True, output_dtype=np.float32)
    stft, frame_size, hop_size = wc.stft_compute(audio, sr)
    power = wc.spectrogram_power_compute(stft, exponent=2.0)
    power_db = wc.power_to_db_convert(power)
    # Ensure contiguous f32
    power_db = np.ascontiguousarray(power_db, dtype=np.float32)
    return power_db, sr, frame_size, hop_size


if __name__ == "__main__":
    # --- Parent env: helpful defaults (child also sets its own) ----------------
    os.environ.setdefault("NUMBA_NRT_STATS", "1")
    os.environ.setdefault("NUMBA_EXTEND_VARIABLE_LIFETIMES", "0")
    os.environ.setdefault("NUMBA_DEBUGINFO", "1")

    logger = LOGGER

    # Prepare data once; the ROI carries just arrays + scalars
    power_db, sample_rate, frame_size, hop_size = _prepare_inputs(logger)
    roi = _MedianROI(power_db, sample_rate, frame_size, hop_size)

    # VTune output dir
    vtune_output_dir = PROFILE_PATH / "median_filter_pipeline"
    vtune_output_dir.mkdir(parents=True, exist_ok=True)

    # Source dirs for readable Source View
    extra_recursive_source_dirs = [Path(r"X:\Track Analysis")]
    extra_source_dirs = []

    # Make sure the child can import your project layout
    py_path_bits = [
        r"X:\Track Analysis",
        r"V:\Track Analysis\Lib\site-packages",
    ]
    existing = os.environ.get("PYTHONPATH", "")
    child_pythonpath = (os.pathsep.join(py_path_bits + ([existing] if existing else []))).strip(os.pathsep)

    # Doctor instance (in-process diagnostics; profiling uses a child proc)
    doc = Doctor(
        logger,
        py_alloc_exclude_globs=["*doctor/*", "*logging*", "*tests/*"],
        py_alloc_domains_include=[0],
        capture_memory=True,
        track_numba_nrt=True,
    )

    logger.info("Starting VTune profiling (JIT + line tables) ...", separator="main")

    # Run VTune on the minimal callable
    doc.profile_vtune_profile(
        func=roi,
        result_dir=vtune_output_dir,
        analysis_type="hotspots",
        warmup=1,
        repetitions=20,
        sampling_interval_ms=1.0,
        hw_sampling=True,
        finalize=True,
        collect_python=True,
        extra_source_dirs=extra_source_dirs,
        extra_recursive_source_dirs=extra_recursive_source_dirs,
        extra_binary_dirs=[
            Path(r"V:\Track Analysis"),
            Path(r"V:\Track Analysis\Lib\site-packages"),
        ],
        extra_symbol_dirs=[Path(r"C:\Python313")],
        use_ms_symbol_server=True,
        symbol_cache_dir=Path(r"C:\Symbols\VTuneCache"),
        child_env_overrides={
            "PYTHONPATH": child_pythonpath,
            "VTUNE_PROFILER_ENABLE_USERAPI": "1",
            "NUMBA_ENABLE_PROFILING": "1",
            "NUMBA_DEBUGINFO": "1",
            "NUMBA_DEVELOPER_MODE": "1",
            "NUMBA_SOURCE_PATHS": r"X:\Track Analysis",
            "NUMBA_CACHE_DIR": r"X:\Track Analysis\.numba_cache",
            # Optional (only while investigating): lower LLVM aggressiveness
            "NUMBA_OPT": "0",
        }
    )

    logger.info("Done. Open the VTune result in the GUI and enable Inline Mode → Show.", separator="main")
