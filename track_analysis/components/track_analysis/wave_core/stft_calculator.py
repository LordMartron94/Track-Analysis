from typing import Callable, Tuple

import numpy as np
import torch

from track_analysis.components.md_common_python.py_common.logging import HoornLogger


class STFTCalculator:
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._separator: str = self.__class__.__name__

    def compute_stft_matrix(
            self,
            raw_audio: np.ndarray,
            sample_rate: int,
            overlap_factor: float = 0.25,
            frame_size_ms: int = 93,
            window_func: Callable[[bool | int | float ], np.ndarray] = np.hanning,
    ) -> Tuple[np.ndarray, int, int]:
        self._logger.debug(f"Computing STFT matrix with settings: [sample_rate={sample_rate}, "
                           f"overlap_factor={overlap_factor}, frame_size_ms={frame_size_ms}, "
                           f"window_func={window_func.__name__}]", separator=self._separator)
        frame_size_samples = int(sample_rate * (frame_size_ms / 1000.0))
        hop_size_samples = int(frame_size_samples * overlap_factor)

        audio_tensor = torch.from_numpy(raw_audio)
        window_tensor = torch.from_numpy(window_func(frame_size_samples).astype(np.float32))

        stft_tensor = torch.stft(
            input=audio_tensor,
            n_fft=frame_size_samples,
            hop_length=hop_size_samples,
            win_length=frame_size_samples,
            window=window_tensor,
            center=True,
            return_complex=True
        )

        return stft_tensor.numpy(), frame_size_samples, hop_size_samples
