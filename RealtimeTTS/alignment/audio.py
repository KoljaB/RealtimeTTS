from __future__ import annotations

import io
import os
import wave
from typing import Optional, Tuple

import numpy as np

from .._audio_backend import pyaudio


_PCM_FORMATS = {
    pyaudio.paFloat32: (np.float32, 4, 1.0),
    pyaudio.paInt16: (np.int16, 2, 32768.0),
    pyaudio.paInt32: (np.int32, 4, 2147483648.0),
    pyaudio.paInt8: (np.int8, 1, 128.0),
    pyaudio.paUInt8: (np.uint8, 1, 128.0),
}
_CUSTOM_FORMAT = pyaudio.paCustomFormat

_WAV_SAMPLE_TYPES = {
    1: np.uint8,
    2: "<i2",
    3: np.dtype((np.uint8, (3,))),
    4: "<i4",
}


def is_alignable_stream_format(
    stream_format: int,
    channels: int,
    sample_rate: int,
) -> bool:
    if channels <= 0 or sample_rate <= 0:
        return False
    return stream_format in _PCM_FORMATS or stream_format == _CUSTOM_FORMAT


def pcm_chunk_duration_seconds(
    audio_bytes: bytes,
    stream_format: int,
    channels: int,
    sample_rate: int,
) -> Optional[float]:
    if channels <= 0 or sample_rate <= 0:
        return None
    format_info = _PCM_FORMATS.get(stream_format)
    if format_info is None:
        return None
    _, sample_width, _ = format_info
    frame_count = len(audio_bytes) // (sample_width * channels)
    return frame_count / float(sample_rate)


def audio_bytes_to_mono_float32(
    audio_bytes: bytes,
    stream_format: int,
    channels: int,
    sample_rate: int,
) -> Tuple[np.ndarray, int]:
    if not audio_bytes:
        return np.array([], dtype=np.float32), sample_rate

    if stream_format == _CUSTOM_FORMAT:
        return _decode_mp3_to_mono_float32(audio_bytes)

    format_info = _PCM_FORMATS.get(stream_format)
    if format_info is None:
        raise ValueError(f"Unsupported audio stream format for alignment: {stream_format}")

    dtype, _, scale = format_info
    audio = np.frombuffer(audio_bytes, dtype=dtype)
    if channels > 1:
        usable_samples = (len(audio) // channels) * channels
        audio = audio[:usable_samples].reshape((-1, channels)).mean(axis=1)

    if dtype == np.float32:
        audio_float = audio.astype(np.float32, copy=False)
    elif dtype == np.uint8:
        audio_float = (audio.astype(np.float32) - 128.0) / scale
    else:
        audio_float = audio.astype(np.float32) / scale

    return np.clip(audio_float, -1.0, 1.0), sample_rate


def wav_file_to_mono_float32(
    wav_path: str | os.PathLike,
    channel: int | None = None,
) -> Tuple[np.ndarray, int]:
    with wave.open(os.fspath(wav_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        audio_bytes = wav_file.readframes(wav_file.getnframes())

    if channels <= 0 or sample_rate <= 0:
        raise ValueError("WAV file must have a positive channel count and sample rate")
    if not audio_bytes:
        return np.array([], dtype=np.float32), sample_rate

    if channel is not None:
        if channels == 1 and channel != 0:
            raise ValueError("Mono WAV files only support channel 0")
        if not 0 <= channel < channels:
            raise ValueError(
                f"WAV channel index {channel} is outside available channels 0-{channels - 1}"
            )

    audio = _pcm_wav_bytes_to_float32(
        audio_bytes, sample_width, channels=channels, channel=channel
    )
    if channels > 1 and channel is None:
        usable_samples = (len(audio) // channels) * channels
        audio = audio[:usable_samples].reshape((-1, channels)).mean(axis=1)

    return np.clip(audio.astype(np.float32, copy=False), -1.0, 1.0), sample_rate


def compressed_audio_duration_seconds(audio_bytes: bytes) -> float:
    audio, sample_rate = _decode_mp3_to_mono_float32(audio_bytes)
    if sample_rate <= 0:
        return 0.0
    return len(audio) / float(sample_rate)


def _pcm_wav_bytes_to_float32(
    audio_bytes: bytes,
    sample_width: int,
    *,
    channels: int = 1,
    channel: int | None = None,
) -> np.ndarray:
    dtype = _WAV_SAMPLE_TYPES.get(sample_width)
    if dtype is None:
        raise ValueError(f"Unsupported PCM WAV sample width: {sample_width}")

    samples = np.frombuffer(audio_bytes, dtype=dtype)
    if channels > 1 and channel is not None:
        # Select a strided view before converting the chosen channel to float.
        frame_end = (len(samples) // channels) * channels
        samples = samples[channel:frame_end:channels]

    if sample_width == 1:
        return (samples.astype(np.float32) - 128.0) / 128.0
    if sample_width == 3:
        # One row per sample; the dtype retains all three little-endian bytes.
        samples = (
            samples[:, 0].astype(np.int32)
            | (samples[:, 1].astype(np.int32) << 8)
            | (samples[:, 2].astype(np.int32) << 16)
        )
        samples = np.where(samples & 0x800000, samples | ~0xFFFFFF, samples)

    return samples.astype(np.float32) / float(1 << (8 * sample_width - 1))


def _decode_mp3_to_mono_float32(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    from pydub import AudioSegment

    segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format="mp3")
    samples = np.array(segment.get_array_of_samples())
    channels = max(segment.channels, 1)
    if channels > 1:
        samples = samples.reshape((-1, channels)).mean(axis=1)

    scale = float(1 << (8 * segment.sample_width - 1))
    audio = (samples.astype(np.float32) / scale).clip(-1.0, 1.0)
    return audio, int(segment.frame_rate)
