import math
import subprocess
from pathlib import Path
from typing import List, Callable, Tuple

import audioread
import av
import librosa
import numpy as np
import miniaudio
import soundfile
import soxr
from av import AudioResampler, AudioFrame
from miniaudio import SampleFormat
from scipy.signal import resample_poly

from track_analysis.components.md_common_python.py_common.logging import HoornLogger, HoornLoggerBuilder, LogType
from track_analysis.tests.benchmarks.benchmark_suite_interface import IBenchmarkSuite


class AudioReadingBenchmarkSuite(IBenchmarkSuite):
    def __init__(self, logger: HoornLogger):
        super().__init__(logger)
        self._test_path: Path = Path(r"W:\media\music\[02] organized\[01] hq\Classical\Ludovico Einaudi\Elegy For The Arctic\01 Elegy for the Arctic.flac")
        self._target_hz = 22050

    @property
    def benchmark_settings(self) -> Tuple[int, int]:
        return 60, 1

    @property
    def benchmark_suite_name(self) -> str:
        return "Audio Reading V2"

    def get_methods(self) -> List[Callable]:
        return [
            self._librosa_reading,
            self._mini_audio_reading,
            self._soundfile_reading_scipy_resample,
            self._soundfile_reading_soxr_resample,
            self._soundfile_reading_soxr_resample_mq,
            self._soundfile_reading_soxr_resample_lq,
            self._ffmpeg_reading,
            self._ffmpeg_reading_multithreaded,
            # self._py_av_reading,
            # self._audio_read_reading_scipy_resample,
            # self._audio_read_reading_soxr_resample
        ]

    def _librosa_reading(self):
        # self._logger.debug("LIBROSA READING")

        samples, sample_rate = librosa.load(self._test_path, sr=22050, mono=True, dtype=np.float32)
        # self._logger.debug(f"SHAPE: {samples.shape}")
        # self._logger.debug(f"DTYPE: {samples.dtype}")
        # self._logger.debug(f"SAMPLE RATE: {sample_rate}")

    def _mini_audio_reading(self):
        # self._logger.debug("MINI-AUDIO READING")
        decoded_audio = miniaudio.decode_file(
            str(self._test_path),
            output_format=SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=self._target_hz,
        )
        samples = np.frombuffer(decoded_audio.samples, dtype=np.float32)
        sample_rate = decoded_audio.sample_rate

        # self._logger.debug(f"SHAPE: {samples.shape}")
        # self._logger.debug(f"DTYPE: {samples.dtype}")
        # self._logger.debug(f"SAMPLE RATE: {sample_rate}")

    def _soundfile_reading_scipy_resample(self):
        # self._logger.debug("SOUNDFILE READING (SCIPY)")

        samples, sample_rate = soundfile.read(self._test_path, dtype='float32')

        samples = samples.mean(axis=1)

        if sample_rate != self._target_hz:
            g = math.gcd(sample_rate, self._target_hz)
            up = self._target_hz // g
            down = sample_rate // g
            samples = resample_poly(samples, up, down)
            sample_rate = self._target_hz

        # self._logger.debug(f"SHAPE: {samples.shape}")
        # self._logger.debug(f"DTYPE: {samples.dtype}")
        # self._logger.debug(f"SAMPLE RATE: {sample_rate}")

    def _soundfile_reading_soxr_resample(self):
        # self._logger.debug("SOUNDFILE READING (SOXR)")

        samples, sample_rate = soundfile.read(str(self._test_path), dtype='float32', always_2d=True)
        samples = samples.mean(axis=1)  # mono
        if sample_rate != self._target_hz:
            samples = soxr.resample(samples, sample_rate, self._target_hz, quality='VHQ')
        samples = samples.astype(np.float32, copy=False)
        sample_rate = self._target_hz

        # self._logger.debug(f"SHAPE: {samples.shape}")
        # self._logger.debug(f"DTYPE: {samples.dtype}")
        # self._logger.debug(f"SAMPLE RATE: {sample_rate}")

    def _soundfile_reading_soxr_resample_mq(self):
        # self._logger.debug("SOUNDFILE READING (SOXR MQ)")

        samples, sample_rate = soundfile.read(str(self._test_path), dtype='float32', always_2d=True)
        samples = samples.mean(axis=1)  # mono
        if sample_rate != self._target_hz:
            # Use 'MQ' (Medium Quality) or 'LQ' (Low Quality) instead of 'VHQ'
            samples = soxr.resample(samples, sample_rate, self._target_hz, quality='MQ')
        samples = samples.astype(np.float32, copy=False)
        sample_rate = self._target_hz

    def _soundfile_reading_soxr_resample_lq(self):
        # self._logger.debug("SOUNDFILE READING (SOXR MQ)")

        samples, sample_rate = soundfile.read(str(self._test_path), dtype='float32', always_2d=True)
        samples = samples.mean(axis=1)  # mono
        if sample_rate != self._target_hz:
            samples = soxr.resample(samples, sample_rate, self._target_hz, quality='LQ')
        samples = samples.astype(np.float32, copy=False)
        sample_rate = self._target_hz

    def _ffmpeg_reading(self):
        # self._logger.debug("FFMPEG READING")

        cmd = [
            "ffmpeg", "-v", "error", "-i", str(self._test_path),
            "-vn", "-ac", "1",
            "-ar", str(self._target_hz),
            "-f", "f32le", "pipe:1"
        ]
        out = subprocess.check_output(cmd)
        samples = np.frombuffer(out, dtype=np.float32)
        sample_rate = self._target_hz

        # self._logger.debug(f"SHAPE: {samples.shape}")
        # self._logger.debug(f"DTYPE: {samples.dtype}")
        # self._logger.debug(f"SAMPLE RATE: {sample_rate}")

    def _ffmpeg_reading_multithreaded(self):
        # self._logger.debug("FFMPEG READING (Multi-threaded)")

        cmd = [
            "ffmpeg", "-v", "error", "-i", str(self._test_path),
            "-vn", "-ac", "1",
            "-ar", str(self._target_hz),
            "-threads", "16",
            "-f", "f32le", "pipe:1"
        ]
        out = subprocess.check_output(cmd)
        samples = np.frombuffer(out, dtype=np.float32)
        sample_rate = self._target_hz

    def _py_av_reading(self):
        # self._logger.debug("PYTHON AV READING")

        out = []
        with av.open(str(self._test_path)) as container:
            stream = container.streams.audio[0]
            resampler = AudioResampler(format="fltp", layout="mono", rate=self._target_hz)
            for frame in container.decode(stream):
                resampled: List[AudioFrame] = resampler.resample(frame)
                for resampled_frame in resampled:
                    arr = resampled_frame.to_ndarray().astype(np.float32, copy=False)
                    out.append(arr.mean(axis=0))
        if out:
            samples = np.concatenate(out)
        else:
            samples = np.zeros(0, dtype=np.float32)

        sample_rate = self._target_hz

        # self._logger.debug(f"SHAPE: {samples.shape}")
        # self._logger.debug(f"DTYPE: {samples.dtype}")
        # self._logger.debug(f"SAMPLE RATE: {sample_rate}")

    def _audio_read_reading_scipy_resample(self):
        with audioread.audio_open(str(self._test_path)) as f:
            sample_rate = f.samplerate
            chunks = [np.frombuffer(b, dtype=np.int16).astype(np.float32) / 32768.0 for b in f]
            samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            if f.channels > 1:
                samples = samples.reshape(-1, f.channels).mean(axis=1)
            if sample_rate != self._target_hz:
                g = math.gcd(sample_rate, self._target_hz)
                samples = resample_poly(samples, self._target_hz // g, sample_rate // g).astype(np.float32, copy=False)
                sample_rate = self._target_hz

        # self._logger.debug(f"SHAPE: {samples.shape}")
        # self._logger.debug(f"DTYPE: {samples.dtype}")
        # self._logger.debug(f"SAMPLE RATE: {sample_rate}")

    def _audio_read_reading_soxr_resample(self):
        with audioread.audio_open(str(self._test_path)) as f:
            sample_rate = f.samplerate
            chunks = [np.frombuffer(b, dtype=np.int16).astype(np.float32) / 32768.0 for b in f]
            samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            if f.channels > 1:
                samples = samples.reshape(-1, f.channels).mean(axis=1)
            if sample_rate != self._target_hz:
                samples = soxr.resample(samples, sample_rate, self._target_hz, quality='VHQ')
                sample_rate = self._target_hz


if __name__ == "__main__":
    logger_builder: HoornLoggerBuilder = HoornLoggerBuilder(
        application_name_sanitized="BenchmarkTests"
    )
    logger: HoornLogger = logger_builder.build_console_output().get_logger(min_level=LogType.DEBUG)

    suite = AudioReadingBenchmarkSuite(logger)
    suite._librosa_reading()
    logger.info("-----------------")
    suite._mini_audio_reading()
    logger.info("-----------------")
    suite._soundfile_reading_scipy_resample()
    logger.info("-----------------")
    suite._soundfile_reading_soxr_resample()
    logger.info("-----------------")
    suite._ffmpeg_reading()
    logger.info("-----------------")
    suite._py_av_reading()
    logger.info("-----------------")
    suite._audio_read_reading_scipy_resample()

