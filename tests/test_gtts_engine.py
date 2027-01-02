import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from pydub import AudioSegment


@pytest.fixture
def gtts_module(monkeypatch):
    provider = ModuleType("gtts")
    provider.gTTS = Mock()
    provider.lang = ModuleType("gtts.lang")
    monkeypatch.setitem(sys.modules, "gtts", provider)
    monkeypatch.setitem(sys.modules, "gtts.lang", provider.lang)

    pyaudio = ModuleType("pyaudio")
    pyaudio.paInt16 = 8
    monkeypatch.setitem(sys.modules, "pyaudio", pyaudio)

    path = Path(__file__).resolve().parents[1] / "RealtimeTTS/engines/gtts_engine.py"
    spec = importlib.util.spec_from_file_location(
        "RealtimeTTS.engines._gtts_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stream_info_plays_the_audio_at_its_real_length(
    gtts_module, monkeypatch, tmp_path
):
    # Google Translate sends 24 kHz mono MP3; stand in for the decoded download.
    speech = AudioSegment.silent(duration=1000, frame_rate=24000)
    decoder = SimpleNamespace(from_file=lambda *args, **kwargs: speech)
    monkeypatch.setattr(gtts_module, "AudioSegment", decoder)
    engine = gtts_module.GTTSEngine()
    engine.file_path = str(tmp_path / "speech.wav")

    assert engine.synthesize("Hello")
    _, channels, rate = engine.get_stream_info()
    samples = len(engine.queue.get_nowait()) / 2 / channels
    assert samples / rate == pytest.approx(speech.duration_seconds)
