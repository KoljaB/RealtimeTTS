import importlib
import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import RealtimeTTS.engines as engines


@pytest.fixture
def prepare(monkeypatch):
    # the filter is plain text handling; stub the heavy imports so it runs without torch,
    # and load a private copy of the module so nothing stubbed stays in sys.modules
    torch = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.multiprocessing", torch.multiprocessing)
    for name in ("pyaudio", "tqdm"):
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.tqdm = MagicMock()
            monkeypatch.setitem(sys.modules, name, stub)
    spec = importlib.util.spec_from_file_location(
        "RealtimeTTS.engines.coqui_engine", f"{engines.__path__[0]}/coqui_engine.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = SimpleNamespace(prepare_text_callback=None)
    return lambda text: module.CoquiEngine._prepare_text_for_synthesis(engine, text)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("İyi geceler.", "İyi geceler"),
        ("Übermorgen kommt sie.", "Übermorgen kommt sie"),
        ("Это 5 рублей.", "Это 5 рублей"),
        ("नमस्ते दोस्त।", "नमस्ते दोस्त।"),
    ],
)
def test_keeps_a_sentence_that_starts_with_a_non_ascii_letter(prepare, text, expected):
    assert prepare(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ('"Hello there."', "Hello there"),
        ("- Item one.", "Item one"),
        ("_note_ here.", "note_ here"),
    ],
)
def test_still_strips_leading_punctuation(prepare, text, expected):
    assert prepare(text) == expected
