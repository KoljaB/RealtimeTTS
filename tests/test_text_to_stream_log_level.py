"""The level argument of TextToAudioStream controls its log output (#100)."""

import logging

from RealtimeTTS import TextToAudioStream
import RealtimeTTS.stream_player as stream_player
import RealtimeTTS.text_to_stream as text_to_stream
from tests.test_text_to_stream_alignment import _FakePyAudio, _PCMEngine


def _make_stream(monkeypatch, **kwargs):
    monkeypatch.setattr(stream_player.pyaudio, "PyAudio", _FakePyAudio)
    return TextToAudioStream(_PCMEngine(), tokenizer="rule-based", **kwargs)


def test_level_sets_the_module_logger_level(monkeypatch):
    logger = logging.getLogger("RealtimeTTS.text_to_stream")
    previous = logger.level
    try:
        stream = _make_stream(monkeypatch, level=logging.DEBUG)
        assert stream.level == logging.DEBUG
        assert logger.level == logging.DEBUG
        assert logger.isEnabledFor(logging.INFO)

        _make_stream(monkeypatch, level=logging.ERROR)
        assert logger.level == logging.ERROR
        assert not logger.isEnabledFor(logging.WARNING)
    finally:
        logger.setLevel(previous)


def test_without_level_the_configured_level_is_kept(monkeypatch):
    logger = logging.getLogger("RealtimeTTS.text_to_stream")
    previous = logger.level
    try:
        logger.setLevel(logging.INFO)
        stream = _make_stream(monkeypatch)
        assert stream.level is None
        assert logger.level == logging.INFO
    finally:
        logger.setLevel(previous)
