import queue
import threading
import types
from unittest.mock import patch

import numpy as np
import pyaudio
import pytest

from RealtimeTTS import TextToAudioStream
from RealtimeTTS.stream_player import AudioConfiguration, StreamPlayer
from tests.test_text_to_stream_alignment import _PCMEngine


class _EmptyBuffer:
    def empty(self):
        return True


class _StoppingBufferManager:
    def __init__(self, player):
        self.player = player
        self.audio_buffer = _EmptyBuffer()
        self.cleared = False

    def get_from_buffer(self):
        self.player.playback_active = False
        return False, None

    def clear_buffer(self):
        self.cleared = True


class _FakeAudioStream:
    def __init__(self):
        self.closed = False

    def close_stream(self):
        self.closed = True


@pytest.mark.parametrize("mpeg", [False, True], ids=["pcm", "mpeg"])
@pytest.mark.parametrize("action", ["resume", "stop"])
def test_pause_before_first_audio(monkeypatch, mpeg, action):
    engine = _PCMEngine()
    if mpeg:
        engine.get_stream_info = lambda: (pyaudio.paCustomFormat, -1, -1)

    started = threading.Event()
    chunks = []
    with patch("RealtimeTTS.stream_player.AudioStream") as audio_stream:
        output = audio_stream.return_value
        output.config = AudioConfiguration(*engine.get_stream_info())
        output.actual_sample_rate = output.config.rate
        output.pyaudio_instance.get_sample_size.return_value = 2
        write = output.mpv_process.stdin.write if mpeg else output.stream.write
        stream = TextToAudioStream(
            engine, tokenizer="rule-based", on_audio_stream_start=started.set
        )

    # Synchronize with the playback thread without sleeping or opening a device.
    paused = threading.Event()
    is_paused = stream.player.pause_event.is_set

    def observe_pause():
        if is_paused():
            paused.set()
            return True
        return False

    monkeypatch.setattr(stream.player.pause_event, "is_set", observe_pause)
    stream.feed("First sentence.").play_async(
        before_sentence_synthesized=lambda _: stream.pause(),
        on_audio_chunk=chunks.append,
    )
    try:
        assert paused.wait(timeout=2)
        assert not started.is_set()
        write.assert_not_called()
        assert chunks == []
        if action == "resume":
            stream.resume()
            stream.play_thread.join(timeout=2)
            assert not stream.is_playing()
    finally:
        stream.stop()

    if action == "resume":
        assert started.is_set()
        assert b"".join(chunks) == bytes(engine.sample_rate * 2)
        assert [call.args[0] for call in write.call_args_list] == chunks
    else:
        assert not started.is_set()
        write.assert_not_called()
        assert chunks == []
    assert not stream.is_playing()
    assert not is_paused()


def test_process_buffer_marks_playback_inactive_on_exit():
    player = object.__new__(StreamPlayer)
    player.playback_active = True
    player.immediate_stop = threading.Event()
    player.on_playback_stop = None
    player.buffer_manager = _StoppingBufferManager(player)

    player._process_buffer()

    assert player.playback_active is False


def test_immediate_stop_joins_and_cleans_up_playback_thread():
    player = object.__new__(StreamPlayer)
    player.playback_active = True
    player.immediate_stop = threading.Event()
    player.pause_event = threading.Event()
    player.pause()
    player.audio_stream = _FakeAudioStream()
    player.buffer_manager = _StoppingBufferManager(player)

    def playback_worker():
        player.immediate_stop.wait(timeout=1.0)
        player.playback_active = False

    player.playback_thread = threading.Thread(target=playback_worker)
    player.playback_thread.start()

    player.stop(immediate=True)

    assert player.playback_active is False
    assert player.audio_stream.closed is True
    assert player.buffer_manager.cleared is True
    assert player.playback_thread is None
    assert player.immediate_stop.is_set() is False
    assert player.pause_event.is_set() is False


@pytest.mark.parametrize("chunk_size", [1, 6, 9])
def test_playout_preserves_complete_stereo_frames(chunk_size):
    config = AudioConfiguration(
        format=pyaudio.paInt16, channels=2, playout_chunk_size=chunk_size
    )
    writes = []
    with patch("RealtimeTTS.stream_player.AudioStream") as audio_stream:
        stream = audio_stream.return_value
        stream.config = config
        stream.actual_sample_rate = config.rate
        stream.pyaudio_instance.get_sample_size.return_value = 2
        stream.stream.write.side_effect = writes.append
        player = StreamPlayer(queue.Queue(), queue.Queue(), config)

    player.volume = 0.5
    samples = np.arange(20, dtype=np.int16)
    player._play_wav_chunk(samples.tobytes())

    assert all(len(chunk) % 4 == 0 for chunk in writes)
    assert len(writes[0]) == max(4, chunk_size // 4 * 4)
    assert b"".join(writes) == (samples // 2).tobytes()


class _CountingStream:
    """Records the total number of bytes handed to the audio device."""

    def __init__(self):
        self.bytes_written = 0

    def write(self, data):
        self.bytes_written += len(data)


def _play_one_second(source_rate, device_rate):
    """Feed one second of int16 mono audio at ``source_rate`` into a player
    whose device runs at ``device_rate`` and return (player, stream)."""
    player = object.__new__(StreamPlayer)
    player.muted = False
    player.volume = 1.0
    player.first_chunk_played = True
    player.on_playback_start = None
    player.on_word_spoken = None
    player.on_audio_chunk = None
    player.seconds_played = 0.0
    player.timings = queue.Queue()
    player.timings_list = []
    player.pause_event = threading.Event()
    player.immediate_stop = threading.Event()

    config = types.SimpleNamespace(
        format=pyaudio.paInt16,
        rate=source_rate,
        channels=1,
        playout_chunk_size=8192,
    )
    stream = _CountingStream()
    player.audio_stream = types.SimpleNamespace(
        config=config,
        actual_sample_rate=device_rate,
        pyaudio_instance=types.SimpleNamespace(get_sample_size=lambda fmt: 2),
        stream=stream,
    )

    chunk = np.zeros(source_rate, dtype=np.int16).tobytes()  # 1.0 s mono
    player._play_wav_chunk(chunk)
    return player, stream


def test_seconds_played_tracks_device_output_rate_when_resampling():
    # Device opens at 48 kHz while the engine emits 24 kHz, so each chunk is
    # resampled up before being written. seconds_played must count the bytes
    # that actually reached the device (at the device rate), not divide the
    # resampled byte count by the source rate -- doing the latter scales the
    # playback clock (and the word-timing callbacks it drives) by the resample
    # ratio, here 2x.
    sample_width, channels = 2, 1
    player, stream = _play_one_second(source_rate=24000, device_rate=48000)
    expected = stream.bytes_written / (48000 * sample_width * channels)
    assert expected == 1.0  # one second really was written to the device
    assert abs(player.seconds_played - expected) < 1e-9


def test_seconds_played_unchanged_without_resampling():
    sample_width, channels = 2, 1
    player, stream = _play_one_second(source_rate=24000, device_rate=24000)
    expected = stream.bytes_written / (24000 * sample_width * channels)
    assert abs(player.seconds_played - expected) < 1e-9
