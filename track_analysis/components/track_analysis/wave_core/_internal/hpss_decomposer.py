from typing import Tuple

import numpy as np
import torch

from track_analysis.components.md_common_python.py_common.logging import HoornLogger


class HPSSDecomposer:
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._separator: str = self.__class__.__name__

    def hpss_decompose(
            self,
            original_stft: np.ndarray,
            harmonic_power: np.ndarray,
            percussive_power: np.ndarray,
            harmonic_margin: float = 1.0,
            percussive_margin: float = 6.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._logger.trace(f"Computing binary mask with configuration: [harmonic_margin={harmonic_margin}, percussive_margin={percussive_margin}]", separator=self._separator)

        harmonic_tensor = torch.from_numpy(harmonic_power).to('cpu')
        percussive_tensor = torch.from_numpy(percussive_power).to('cpu')
        original_stft_tensor = torch.from_numpy(original_stft).to('cpu')

        harmonic_threshold = (harmonic_margin ** 2) * percussive_tensor
        harmonic_mask = (harmonic_tensor >= harmonic_threshold).to(harmonic_tensor.dtype)

        percussive_threshold = (percussive_margin ** 2) * harmonic_tensor
        percussive_mask = (percussive_tensor >= percussive_threshold).to(harmonic_tensor.dtype)
        percussive_mask = torch.minimum(percussive_mask, 1.0 - harmonic_mask)

        harmonic = (original_stft_tensor * harmonic_mask).cpu().numpy()
        percussive = (original_stft_tensor * percussive_mask).cpu().numpy()

        return harmonic, percussive
