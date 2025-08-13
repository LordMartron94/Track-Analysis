from pathlib import Path
from typing import List, Callable, Tuple

import librosa
import numpy as np
import numpy.fft
import torch
from numpy.lib.stride_tricks import as_strided
from scipy.signal import ShortTimeFFT

from track_analysis.components.md_common_python.py_common.logging import HoornLogger, HoornLoggerBuilder, LogType
from track_analysis.components.track_analysis.wave_core.wave_core import WaveCore
from track_analysis.components.track_analysis.wave_scope.wave_scope import WaveScope
from track_analysis.tests.benchmarks.benchmark_suite_interface import IBenchmarkSuite


class STFTSuite(IBenchmarkSuite):
    def __init__(self, logger: HoornLogger):
        super().__init__(logger)
        test_path: Path = Path(r"W:\media\music\[02] organized\[01] hq\Classical\Ludovico Einaudi\Elegy For The Arctic\01 Elegy for the Arctic.flac")
        self._raw_audio, self._sample_rate = WaveCore(logger).read_file(test_path)

        self._frame_size = 2048
        self._hop_size = 512
        self._window_func = np.hanning

    @property
    def benchmark_settings(self) -> Tuple[int, int]:
        return 10, 2

    @property
    def benchmark_suite_name(self) -> str:
        return "STFT V2"

    def get_methods(self) -> List[Callable]:
        return [
            self._stft_manual,
            self._stft_librosa,
            # self._stft_scipy,
            self._stft_torchaudio_cpu,
            self._stft_torchaudio_gpu
        ]

    def _stft_manual(self) -> np.ndarray:
        # Pad audio to ensure no samples are missed.
        padded = np.pad(self._raw_audio, pad_width=int(self._frame_size / 2))

        # Calculate the number of frames which is basically a sliding window function.
        # First frame + all that can be traveled without going beyond the frames, divided by the amount to move.
        padded_length = padded.shape[0]

        num_frames = 1 + (padded_length - self._frame_size) // self._hop_size

        # Get a 2d array: num_frames, frame size; thus for every frame, every sample within that frame.
        frames = as_strided(padded, shape=(num_frames, self._frame_size), strides=(self._hop_size*padded.itemsize, padded.itemsize))

        # Get the window function to mitigate artifacts from chunking.
        window = self._window_func(self._frame_size)

        # Apply the window function to the frames.
        applied_window = window * frames

        # Perform a fast Real Fast Fourier Transform to get the frequencies. Output shape: frames, frequencies
        stft_matrix = numpy.fft.rfft(applied_window, axis=1)
        stft_matrix = stft_matrix.T # Transpose into frequencies, frames

        return stft_matrix

    def _stft_librosa(self) -> np.ndarray:
        stft_matrix = librosa.stft(y=self._raw_audio, hop_length=self._hop_size, n_fft=self._frame_size)
        return stft_matrix

    def _stft_scipy(self) -> np.ndarray:
        SFT = ShortTimeFFT(
            win=self._window_func(self._frame_size),
            hop=self._hop_size,
            fs=self._sample_rate,
            mfft=self._frame_size
        )

        stft_matrix = SFT.stft(self._raw_audio)
        return stft_matrix

    def _stft_torchaudio_cpu(self) -> np.ndarray:
        """Computes STFT using PyTorch/torchaudio."""
        audio_tensor = torch.from_numpy(self._raw_audio).to('cpu')
        window_tensor = torch.from_numpy(self._window_func(self._frame_size).astype(np.float32)).to('cpu')

        stft_tensor = torch.stft(
            input=audio_tensor,
            n_fft=self._frame_size,
            hop_length=self._hop_size,
            win_length=self._frame_size,
            window=window_tensor,
            center=True,
            return_complex=True
        )

        return stft_tensor.cpu().numpy()

    def _stft_torchaudio_gpu(self) -> np.ndarray:
        audio_tensor = torch.from_numpy(self._raw_audio).to('cuda')
        window_tensor = torch.from_numpy(self._window_func(self._frame_size).astype(np.float32)).to('cuda')

        stft_tensor = torch.stft(
            input=audio_tensor,
            n_fft=self._frame_size,
            hop_length=self._hop_size,
            win_length=self._frame_size,
            window=window_tensor,
            center=True,
            return_complex=True
        )

        return stft_tensor.cpu().numpy()

if __name__ == "__main__":
    logger_builder: HoornLoggerBuilder = HoornLoggerBuilder(application_name_sanitized="BenchmarkTests")
    logger: HoornLogger = logger_builder.build_console_output().get_logger(min_level=LogType.DEBUG)

    visualizer = WaveScope(logger)
    suite = STFTSuite(logger)

    # --- Run all four STFT implementations ---
    manual_stft = suite._stft_manual()
    librosa_stft = suite._stft_librosa()
    scipy_stft = suite._stft_scipy()
    torchaudio_stft = suite._stft_torchaudio_cpu()

    # --- Prepare all four matrices for plotting ---
    manual_prepared = visualizer.prepare_stft_for_plotting(manual_stft, title="Manual")
    librosa_prepared = visualizer.prepare_stft_for_plotting(librosa_stft, title="Librosa")
    scipy_prepared = visualizer.prepare_stft_for_plotting(scipy_stft, title="SciPy")
    torchaudio_prepared = visualizer.prepare_stft_for_plotting(torchaudio_stft, title="torchaudio")

    # --- Use the composer to display all results in a 2x2 grid ---
    visualizer.plot_composer([
        manual_prepared,
        librosa_prepared,
        scipy_prepared,
        torchaudio_prepared
    ], main_title="STFT Implementation Comparison")
