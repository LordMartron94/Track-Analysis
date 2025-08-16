import time
from pathlib import Path
from typing import Tuple, Callable

import numpy as np

from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.md_common_python.py_common.time_handling import TimeUtils
from track_analysis.components.track_analysis.blaze.blaze import Blaze
from track_analysis.components.track_analysis.wave_core._internal.audio_reader import AudioReader
from track_analysis.components.track_analysis.wave_core._internal.hpss_decomposer import HPSSDecomposer
from track_analysis.components.track_analysis.wave_core._internal.median_filter_calculator import MedianFilterCalculator
from track_analysis.components.track_analysis.wave_core._internal.stft_calculator import STFTCalculator


class WaveCore:
    """
    High-Level API for dealing with audio-processing.

    You can expect the highest possible performance for the provided methods, as every method is meticulously benchmarked and compared.
    All to provide the best speed as is possible within Python's limits.

    Uses the `Blaze` library internally for extremely fast computations where applicable.
    """
    def __init__(self, logger: HoornLogger):
        self._logger = logger
        self._separator: str = self.__class__.__name__

        self._blaze: Blaze = Blaze(logger)
        self._reader = AudioReader()
        self._stft_calculator = STFTCalculator(logger)
        self._median_filter_calculator = MedianFilterCalculator(logger, self._blaze, self.db_to_power_convert)
        self._hpss_decomposer = HPSSDecomposer(logger)
        self._time_utils = TimeUtils()

    #region BASIC

    def file_read(self,
                  audio_path: Path,
                  output_sample_rate: int | None = 22050,
                  convert_to_mono: bool = True,
                  output_dtype: np.dtype = np.float32) -> Tuple[np.ndarray, int]:
        """
        Reads a file from a path.

        Args:
            audio_path: Path to the audio file.
            output_sample_rate: Sample rate of the output file. If set to None, will use the audio's original sampling rate.
            convert_to_mono: Whether to convert the audio file to mono.
            output_dtype: Data type of the output sample array.

        Returns:
            A tuple consisting of the samples in the specified format and the sample rate of the output.
            The sample array is in the shape (samples, channels) for multichannel audio. For mono it is (samples,).
        """
        return self._reader.file_read(audio_path, output_sample_rate, convert_to_mono, output_dtype)

    #endregion BASIC

    #region STFT

    def stft_compute(
            self,
            raw_audio: np.ndarray,
            sample_rate: int,
            overlap_factor: float = 0.25,
            frame_size_ms: int = 93,
            window_func: Callable[[int], np.ndarray] = np.hanning,
    ) -> Tuple[np.ndarray, int, int]:
        """
        Computes the Short-Time Fourier Transform (STFT) of an audio signal.

        Args:
            raw_audio (np.ndarray): The input audio signal.
            sample_rate (int): The sample rate of the audio.
            overlap_factor: The amount of overlap between frames.
            frame_size_ms (int): The desired frame size in milliseconds.
            window_func: The window function to apply.

        Returns:
            Item 1: The complex-valued STFT matrix with shape (frequencies, frames).
            Item 2: The frame size (samples) used in the STFT.
            Item 3: The hop size (samples) used in the STFT.
        """
        return self._stft_calculator.stft_compute(
            raw_audio,
            sample_rate,
            overlap_factor,
            frame_size_ms,
            window_func,
        )

    #endregion STFT

    #region MEDIAN

    def median_filter_compute_harmonic_and_percussive(
            self,
            power_db_spectrogram: np.ndarray,
            audio_sample_rate: int,
            frame_size_samples: int,
            hop_size_samples: int,
            *,
            harmonic_time_s: float = 0.75,
            percussive_band_hz: float = 400.0,
            harmonic_kernel_frames: int | None = None,
            percussive_kernel_bins: int | None = None,
            return_power: bool = True,
            num_bins: int = 4096
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes harmonic and percussive components using median filtering.

        This function separates a power spectrogram into its harmonic and percussive
        parts by applying median filters along the time and frequency axes,
        respectively.

        Args:
            power_db_spectrogram (np.ndarray): The input power dB spectrogram, expected as a
                2D array of shape `[frequency, time]` (expected in 10*log(power) format).
            audio_sample_rate (int): Sample rate of the original audio in Hz.
            frame_size_samples (int): The frame size (e.g., FFT window size) in samples.
            hop_size_samples (int): The hop size between frames in samples.
            harmonic_time_s (float): The length of the median filter for harmonic
                separation in seconds. Used if `harmonic_kernel_frames` is not set.
            percussive_band_hz (float): The width of the median filter for percussive
                separation in Hertz. Used if `percussive_kernel_bins` is not set.
            harmonic_kernel_frames (int | None): An explicit size for the harmonic
                filter kernel in frames. If provided, this overrides `harmonic_time_s`.
            percussive_kernel_bins (int | None): An explicit size for the percussive
                filter kernel in frequency bins. If provided, this overrides
                `percussive_band_hz`.
            return_power (bool): Whether to return a power spectrogram instead of a decibels one.
            num_bins (int): The number of bins to use for quantization. Values between 2048 and 4096 are recommended for speed and quality.

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing the harmonic and
                percussive spectrograms, respectively. Both have the same shape as
                the input `power_db_spectrogram`.

        Notes:
            This implementation uses a high-performance, Numba-jitted kernel that
            is approximately 6x faster than the equivalent `scipy.ndimage.median_filter`
            implementation when using dB domain. To achieve this speed, float values are temporarily
            quantized to 16-bit integers, resulting in a tiny, typically
            imperceptible, loss of precision.
        """
        return self._median_filter_calculator.median_filter_compute_harmonic_and_percussive(
            power_db_spectrogram,
            audio_sample_rate,
            frame_size_samples,
            hop_size_samples,
            harmonic_time_s=harmonic_time_s,
            percussive_band_hz=percussive_band_hz,
            harmonic_kernel_frames=harmonic_kernel_frames,
            percussive_kernel_bins=percussive_kernel_bins,
            return_power=return_power,
            num_bins=num_bins
        )

    def median_filter_compute_harmonic(
            self,
            power_db_spectrogram: np.ndarray,
            audio_sample_rate: int,
            hop_size_samples: int,
            *,
            harmonic_time_s: float = 0.75,
            harmonic_kernel_frames: int | None = None,
            return_power: bool = True,
            num_bins: int = 4096
    ) -> np.ndarray:
        """Computes harmonic component using median filtering.

        This function separates a power spectrogram into its harmonic
        part by applying a median filter along the time axis.

        Args:
            power_db_spectrogram (np.ndarray): The input power dB spectrogram, expected as a
                2D array of shape `[frequency, time]` (expected in 10*log(power) format).
            audio_sample_rate (int): Sample rate of the original audio in Hz.
            hop_size_samples (int): The hop size between frames in samples.
            harmonic_time_s (float): The length of the median filter for harmonic
                separation in seconds. Used if `harmonic_kernel_frames` is not set.
            harmonic_kernel_frames (int | None): An explicit size for the harmonic
                filter kernel in frames. If provided, this overrides `harmonic_time_s`.
            return_power (bool): Whether to return a power spectrogram instead of a decibels one.
            num_bins (int): The number of bins to use for quantization. Values between 2048 and 4096 are recommended for speed and quality.

        Returns:
            np.ndarray: An array containing the harmonic component. It has the same shape as
                the input `power_db_spectrogram`.

        Notes:
            This implementation uses a high-performance, Numba-jitted kernel that
            is approximately 6x faster than the equivalent `scipy.ndimage.median_filter`
            implementation when using dB domain. To achieve this speed, float values are temporarily
            quantized to 16-bit integers, resulting in a tiny, typically
            imperceptible, loss of precision.
        """
        return self._median_filter_calculator.median_filter_compute_horizontal(
            power_db_spectrogram,
            audio_sample_rate,
            hop_size_samples,
            harmonic_time_s=harmonic_time_s,
            harmonic_kernel_frames=harmonic_kernel_frames,
            return_power=return_power,
            num_bins=num_bins
        )

    def median_filter_compute_percussive(
            self,
            power_db_spectrogram: np.ndarray,
            audio_sample_rate: int,
            frame_size_samples: int,
            *,
            percussive_band_hz: float = 400.0,
            percussive_kernel_bins: int | None = None,
            return_power: bool = True,
            num_bins: int = 4096
    ) -> np.ndarray:
        """Computes percussive component using median filtering.

        This function separates a power spectrogram into its percussive
        part by applying a median filter along the frequency axis.

        Args:
            power_db_spectrogram (np.ndarray): The input power dB spectrogram, expected as a
                2D array of shape `[frequency, time]` (expected in 10*log(power) format).
            audio_sample_rate (int): Sample rate of the original audio in Hz.
            frame_size_samples (int): The frame size (e.g., FFT window size) in samples.
            percussive_band_hz (float): The width of the median filter for percussive
                separation in Hertz. Used if `percussive_kernel_bins` is not set.
            percussive_kernel_bins (int | None): An explicit size for the percussive
                filter kernel in frequency bins. If provided, this overrides
                `percussive_band_hz`.
            return_power (bool): Whether to return a power spectrogram instead of a decibels one.
            num_bins (int): The number of bins to use for quantization. Values between 2048 and 4096 are recommended for speed and quality.

        Returns:
            np.ndarray: An array containing the percussive component. It has the same shape as
                the input `power_db_spectrogram`.

        Notes:
            This implementation uses a high-performance, Numba-jitted kernel that
            is approximately 6x faster than the equivalent `scipy.ndimage.median_filter`
            implementation when using dB domain. To achieve this speed, float values are temporarily
            quantized to 16-bit integers, resulting in a tiny, typically
            imperceptible, loss of precision.
        """
        return self._median_filter_calculator.median_filter_compute_vertical(
            power_db_spectrogram,
            audio_sample_rate,
            frame_size_samples,
            percussive_band_hz=percussive_band_hz,
            percussive_kernel_bins=percussive_kernel_bins,
            return_power=return_power,
            num_bins=num_bins
        )

    #endregion MEDIAN

    #region SPECTROGRAM

    @staticmethod
    def spectrogram_power_compute(stft_matrix: np.ndarray, exponent: float = 2.0) -> np.ndarray:
        """
        Convenience method to directly compute a power spectrogram from a complex STFT matrix.

        Args:
            stft_matrix (np.ndarray): The complex STFT matrix.
            exponent (float): The exponent to use for the magnitude computation.

        Returns:
            np.ndarray: The power spectrogram.
        """

        return np.abs(stft_matrix) ** exponent

    @staticmethod
    def spectrogram_magnitude_compute(stft_matrix: np.ndarray) -> np.ndarray:
        """
        Computes the magnitudes of the stft matrix by a simple absolute value function.

        Args:
            stft_matrix: The stft matrix to compute magnitudes from.

        Returns:
            The magnitudes of the stft matrix.
        """
        return np.abs(stft_matrix)

    @staticmethod
    def spectrogram_magnitude_to_power_convert(magnitudes_stft: np.ndarray, exponent: float = 2.0) -> np.ndarray:
        """
        Converts the magnitude spectrogram to a power spectrogram.

        Args:
            magnitudes_stft: The stft matrix to compute the squared magnitudes from.
            exponent (float): The exponent to use for the magnitude computation.

        Returns:
            The squared magnitudes of the stft matrix.
        """

        return magnitudes_stft ** exponent

    #endregion SPECTROGRAM

    #region SEPARATION

    def hpss_decompose_pipeline(self,
                                audio: Path | np.ndarray,
                                *,
                                output_sample_rate: int | None = 22050,
                                convert_to_mono: bool = True,
                                dtype: np.dtype = np.float32,
                                stft_overlap_factor: float = 0.25,
                                stft_frame_size_ms: int = 93,
                                stft_window_func: Callable[[int], np.ndarray] = np.hanning,
                                power_compute_exponent: float = 2.0,
                                power_to_db_db_ref: float | Callable = np.max,
                                median_filter_harmonic_time_s: float = 0.75,
                                median_filter_percussive_band_hz: float = 400.0,
                                median_filter_harmonic_kernel_frames: int | None = None,
                                median_filter_percussive_kernel_bins: int | None = None,
                                median_filter_num_bins: int = 4096,
                                harmonic_mask_margin: float = 1.0,
                                percussive_mask_margin: float = 6.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convenience method to perform a full Harmonic–Percussive Source Separation (HPSS)
        from raw audio or an audio file in one call.

        This function sequentially executes:
            1. Audio loading (if a file path is provided)
            2. STFT computation
            3. Power spectrogram calculation
            4. Conversion to decibels
            5. Harmonic and percussive power estimation via median filtering
            6. Binary-mask HPSS decomposition

        It is intended for cases where only the final harmonic/percussive
        STFTs are needed (e.g., benchmarking this pipeline against another
        library) and intermediary results will not be reused.
        If you need access to intermediate computations — for caching,
        inspection, or further processing — call the individual methods
        directly instead of this pipeline.

        Args:
            audio (Path | np.ndarray): Either a file path to the audio or a
                NumPy array of samples. If passing an array, `output_sample_rate`
                must be provided.
            output_sample_rate (int | None): Sample rate to load or resample to.
                If `None` and `audio` is a Path, uses the file's native rate.
            convert_to_mono (bool): Whether to downmix to mono during loading.
            dtype (np.dtype): Data type for the loaded/processed audio samples.
            stft_overlap_factor (float): Frame overlap fraction in STFT (0–1).
            stft_frame_size_ms (int): STFT frame size in milliseconds.
            stft_window_func (Callable[[int], np.ndarray]): Window function for STFT.
            power_compute_exponent (float): Exponent for magnitude-to-power conversion.
            power_to_db_db_ref (float | Callable): Reference level for dB conversion.
            median_filter_harmonic_time_s (float): Median filter length for harmonic
                separation in seconds, if `median_filter_harmonic_kernel_frames` not set.
            median_filter_percussive_band_hz (float): Median filter bandwidth for
                percussive separation in Hz, if `median_filter_percussive_kernel_bins`
                not set.
            median_filter_harmonic_kernel_frames (int | None): Explicit harmonic
                kernel size in frames (overrides `median_filter_harmonic_time_s`).
            median_filter_percussive_kernel_bins (int | None): Explicit percussive
                kernel size in bins (overrides `median_filter_percussive_band_hz`).
            median_filter_num_bins (int): Quantization bins for median filtering;
                higher values improve precision at a performance cost.
            harmonic_mask_margin (float): Power-domain margin for harmonic mask
                decision. Higher values are more conservative.
            percussive_mask_margin (float): Power-domain margin for percussive
                mask decision. Higher values are more conservative.

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                - Harmonic STFT (complex-valued)
                - Percussive STFT (complex-valued)
              Both arrays have the same shape and dtype as the computed STFT.

        Notes:
            - Masks are binary and complementary — each bin is either harmonic or
              percussive, never both.
            - For performance and modularity, consider calling the underlying
              methods individually if intermediate results will be reused.
        """
        start = time.perf_counter()

        if isinstance(audio, Path):
            audio, sample_rate = self.file_read(audio, output_sample_rate, convert_to_mono=convert_to_mono, output_dtype=dtype)
        else:
            if output_sample_rate is None:
                raise ValueError("`output_sample_rate` must be provided if the audio is an array of samples.")
            sample_rate = output_sample_rate

        spectrogram, frame_size, hop_size = self.stft_compute(
            audio,
            sample_rate,
            overlap_factor=stft_overlap_factor,
            frame_size_ms=stft_frame_size_ms,
            window_func=stft_window_func,
        )
        power_spectrogram = self.spectrogram_power_compute(spectrogram, exponent=power_compute_exponent)
        power_db_spectrogram = self.power_to_db_convert(power_spectrogram, power_to_db_db_ref)
        harmonic_power, percussive_power = self.median_filter_compute_harmonic_and_percussive(
            power_db_spectrogram,
            sample_rate,
            frame_size_samples=frame_size,
            hop_size_samples=hop_size,
            harmonic_time_s=median_filter_harmonic_time_s,
            percussive_band_hz=median_filter_percussive_band_hz,
            harmonic_kernel_frames=median_filter_harmonic_kernel_frames,
            percussive_kernel_bins=median_filter_percussive_kernel_bins,
            num_bins=median_filter_num_bins,
            return_power=True
        )

        harmonic, percussive = self.hpss_decompose(
            spectrogram,
            harmonic_power,
            percussive_power,
            harmonic_margin=harmonic_mask_margin,
            percussive_margin=percussive_mask_margin,
        )

        duration = time.perf_counter() - start

        self._logger.debug(f"Finished processing hpss separation in {self._time_utils.format_time(duration, round_digits=8)}!", separator=self._separator)

        return harmonic, percussive

    def hpss_decompose(
            self,
            original_stft: np.ndarray,
            harmonic_power: np.ndarray,
            percussive_power: np.ndarray,
            harmonic_margin: float = 1.0,
            percussive_margin: float = 6.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decompose a complex STFT into harmonic and percussive components using
        complementary **binary masks** derived from precomputed power maps.

        Args:
            original_stft : np.ndarray
                Complex-valued STFT to be masked.
                Shape: (freq_bins, frames) or (..., freq_bins, frames).
                Dtype: complex64/complex128 (phase is preserved).
            harmonic_power : np.ndarray
                Non-negative real-valued **power** estimate emphasizing harmonics
                (typically a median filter along time). Must be the same shape as
                `original_stft` (or broadcastable to it).
            percussive_power : np.ndarray
                Non-negative real-valued **power** estimate emphasizing percussives
                (typically a median filter along frequency). Must match `harmonic_power`
                in shape/broadcasting.
            harmonic_margin : float, optional
                Margin for the harmonic decision. Effective rule in the power domain:
                a bin is **harmonic** if
                    `H >= (harmonic_margin ** 2) * P`.
                Larger values make the harmonic assignment more conservative.
            percussive_margin : float, optional
                Margin for the percussive decision. Effective rule in the power domain:
                    `P >= (percussive_margin ** 2) * H`
                **and** the bin was not already assigned to harmonic (mutual exclusion).
                Larger values make percussive assignment more conservative.

        Returns:
            harmonic : np.ndarray
                STFT with only harmonic bins retained; same shape/dtype as `original_stft`.
            percussive : np.ndarray
                STFT with only percussive bins retained; same shape/dtype as `original_stft`.

        Notes:
            - Masks are **binary** (0/1) and **complementary** (no overlap).
              Ties go to **harmonic** because the harmonic test uses `>=`,
              and the percussive mask is clipped by `(1 - harmonic_mask)`.
            - Inputs should be consistently scaled as **power** maps if you want
              the margin semantics above; the code compares in the power domain.
            - Complexity is O(N) over the number of STFT bins; memory use is linear.
        """

        return self._hpss_decomposer.hpss_decompose(
            original_stft=original_stft,
            harmonic_power=harmonic_power,
            percussive_power=percussive_power,
            harmonic_margin=harmonic_margin,
            percussive_margin=percussive_margin
        )

    #endregion SEPARATION

    #region CONVERSION

    @staticmethod
    def magnitudes_to_db_convert(magnitude_stft: np.ndarray, ref: float | Callable = np.max) -> np.ndarray:
        """
        Transforms the raw magnitude stft to decibels using a standard logarithmic function.

        Args:
            magnitude_stft: The raw magnitude stft to be transformed.
            ref: An optional reference for the 0db value. Can be a function (like np.max) or a float.

        Returns:
            The transformed magnitude stft in decibels.
        """
        if callable(ref):
            ref_value = ref(magnitude_stft)
        else:
            ref_value = np.abs(ref)

        epsilon = 1e-6
        log_spec = np.log10(np.maximum(epsilon, magnitude_stft) / np.maximum(epsilon, ref_value))

        return 20.0 * log_spec

    def power_to_db_convert(self, power_stft: np.ndarray, ref: float | Callable = np.max, epsilon: float = 1e-10, top_threshold_db: float | None = 80) -> np.ndarray:
        """
        Transforms the power stft to decibels using a standard logarithmic function.

        Args:
            power_stft: The power stft to be transformed.
            ref: An optional reference for the 0db value. Can be a function (like np.max) or a float.
            epsilon: A minimum threshold to compute from.
            top_threshold_db: Threshold the output at `top_threshold_db` below the peak. If set to None, will not clamp.

        Returns:
            The transformed power stft in decibels.
        """
        if callable(ref):
            ref_value = ref(power_stft)
        else:
            ref_value = np.abs(ref)

        log_spec: np.ndarray = 10.0 * np.log10(np.maximum(epsilon, power_stft))
        log_spec -= 10.0 * np.log10(np.maximum(epsilon, ref_value))

        if top_threshold_db is not None:
            if top_threshold_db < 0:
                self._logger.warning(f"Top Threshold DB must be set to a non-negative value, got: '{top_threshold_db}' -- skipping clamp", separator=self._separator)
                return log_spec
            log_spec = np.maximum(log_spec, log_spec.max() - top_threshold_db)

        return log_spec

    @staticmethod
    def db_to_power_convert(db_stft: np.ndarray) -> np.ndarray:
        """
        Transforms a decibels stft to power stft.

        Args:
            db_stft: The dB stft to be transformed.

        Returns:
            The transformed dB stft in power.
        """

        return np.power(10.0, db_stft / 10)

    #endregion CONVERSION
