from pathlib import Path
from typing import Tuple, Dict

import miniaudio
import numpy as np
from miniaudio import SoundFileInfo


class UnsupportedFormatError(BaseException):
    def __init__(self, d_type: str):
        super().__init__("Unsupported audio d_type: '{}'".format(d_type))


class AudioReader:
    def __init__(self):
        self._format_mapping: Dict[np.dtype, miniaudio.SampleFormat] = {
            np.uint8: miniaudio.SampleFormat.UNSIGNED8,
            np.int16: miniaudio.SampleFormat.SIGNED16,
            np.int32: miniaudio.SampleFormat.SIGNED32,
            np.float32: miniaudio.SampleFormat.FLOAT32,
        }

    def read_file(self,
                  audio_path: Path,
                  output_sample_rate: int | None,
                  convert_to_mono: bool,
                  output_dtype: np.dtype) -> Tuple[np.ndarray, int]:
        output_format = self._format_mapping.get(
            output_dtype,
            miniaudio.SampleFormat.UNKNOWN
        )

        if output_format == miniaudio.SampleFormat.UNKNOWN:
            raise UnsupportedFormatError(str(output_format))

        file_info: SoundFileInfo = miniaudio.get_file_info(str(audio_path))

        n_channels = 1 if convert_to_mono else file_info.nchannels
        sample_rate = output_sample_rate if output_sample_rate is not None else file_info.sample_rate

        decoded_audio = miniaudio.decode_file(
            str(audio_path),
            output_format=output_format,
            nchannels=n_channels,
            sample_rate=sample_rate,
        )
        samples = np.frombuffer(decoded_audio.samples, dtype=output_dtype)
        sample_rate = decoded_audio.sample_rate

        return samples, sample_rate
