import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def edge_module(monkeypatch):
    provider = ModuleType("edge_tts")
    provider.Communicate = None
    provider.list_voices = None
    monkeypatch.setitem(sys.modules, "edge_tts", provider)

    pyaudio = ModuleType("pyaudio")
    pyaudio.paCustomFormat = 65536
    monkeypatch.setitem(sys.modules, "pyaudio", pyaudio)

    path = Path(__file__).resolve().parents[1] / "RealtimeTTS/engines/edge_engine.py"
    spec = importlib.util.spec_from_file_location(
        "RealtimeTTS.engines._edge_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "metadata",
    [{}, {"gender": "Female"}, {"voice_tag": {"ContentCategories": ["General"]}}],
    ids=["name-only", "no-tags", "no-gender"],
)
def test_voice_display_with_optional_metadata(edge_module, metadata):
    voice = edge_module.EdgeVoice("en-US-JennyNeural", **metadata)

    short, details = str(voice), repr(voice)
    for display in (short, details):
        assert voice.name in display
        assert metadata.get("gender", "Unknown") in display
    if "voice_tag" in metadata:
        assert "General" in details


@pytest.mark.parametrize(
    ("chunks", "raises", "expected_audio"),
    [
        ([], True, []),
        ([], False, []),
        ([b""], True, []),
        ([b"first"], True, [b"first"]),
        ([b"first", b"second"], False, [b"first", b"second"]),
    ],
    ids=["error-before-audio", "no-audio", "empty-chunk", "partial-audio", "complete"],
)
def test_synthesize_reports_whether_audio_was_queued(
    edge_module, monkeypatch, chunks, raises, expected_audio
):
    class Provider:
        def __init__(self, text, voice, **kwargs):
            self.engine_text = text

        async def stream(self):
            yield {"type": "SentenceBoundary"}
            for data in chunks if self.engine_text == "First." else [b"next"]:
                yield {"type": "audio", "data": data}
            if raises and self.engine_text == "First.":
                raise RuntimeError("provider disconnected")

    monkeypatch.setattr(edge_module, "Communicate", Provider)
    engine = edge_module.EdgeEngine()
    engine.set_voice(edge_module.EdgeVoice("test"))

    result = engine.synthesize("First.")
    audio = [engine.queue.get_nowait() for _ in range(engine.queue.qsize())]
    assert (result, audio) == (bool(expected_audio), expected_audio)

    assert engine.synthesize("Next.")
    assert engine.queue.get_nowait() == b"next"
    assert engine.queue.empty()
