"""StyleTTS phonemizer language: set per voice, not hardcoded to en-us."""

import sys
import types

import pytest


class _FakeEspeakBackend:
    created = []

    def __init__(self, language, **kwargs):
        self.language = language
        self.kwargs = kwargs
        _FakeEspeakBackend.created.append(self)


@pytest.fixture
def style_engine_module(monkeypatch):
    """Import the StyleTTS engine with a fake phonemizer, and a stub torch if it is missing."""
    _FakeEspeakBackend.created = []
    phonemizer = types.ModuleType("phonemizer")
    phonemizer.backend = types.SimpleNamespace(EspeakBackend=_FakeEspeakBackend)
    monkeypatch.setitem(sys.modules, "phonemizer", phonemizer)
    try:
        import torch  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.delitem(sys.modules, "RealtimeTTS.engines.style_engine", raising=False)
    from RealtimeTTS.engines import style_engine

    return style_engine


def _engine_without_model(style_engine, voice):
    """An engine whose heavy model loading is skipped."""
    engine = style_engine.StyleTTSEngine.__new__(style_engine.StyleTTSEngine)
    engine.voice = voice
    engine.language = voice.language
    engine.set_all_parameters = lambda **kwargs: None
    return engine


def test_voice_language_defaults_to_en_us(style_engine_module):
    voice = style_engine_module.StyleTTSVoice("config.yml", "model.pth", "ref.wav")

    assert voice.language == "en-us"
    assert "en-us" in str(voice)
    assert "en-us" in repr(voice)


def test_phonemizer_uses_the_given_language(style_engine_module):
    phonemizer = style_engine_module.StyleTTSEngine._create_phonemizer("es")

    assert phonemizer.language == "es"
    assert phonemizer.kwargs == {"preserve_punctuation": True, "with_stress": True}


def test_set_language_rebuilds_only_the_phonemizer(style_engine_module):
    voice = style_engine_module.StyleTTSVoice("config.yml", "model.pth", "ref.wav")
    engine = _engine_without_model(style_engine_module, voice)

    engine.set_language("de")

    assert engine.language == "de"
    assert engine.global_phonemizer.language == "de"


def test_set_voice_switches_the_language(style_engine_module):
    english = style_engine_module.StyleTTSVoice("en.yml", "en.pth", "en.wav")
    spanish = style_engine_module.StyleTTSVoice("es.yml", "es.pth", "es.wav", language="es")
    engine = _engine_without_model(style_engine_module, english)

    engine.set_voice(spanish)

    assert engine.voice is spanish
    assert engine.language == "es"
