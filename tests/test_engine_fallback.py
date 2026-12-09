from collections import Counter
from threading import Event
from types import SimpleNamespace

import pytest

import RealtimeTTS.stream_player as stream_player
import RealtimeTTS.text_to_stream as text_to_stream
from RealtimeTTS import TextToAudioStream
from tests.test_text_to_stream_alignment import _FakePyAudio, _PCMEngine


@pytest.fixture
def stream_for_engines(monkeypatch):
    monkeypatch.setattr(stream_player.pyaudio, "PyAudio", _FakePyAudio)

    def generate_sentences(characters, **kwargs):
        yield from "".join(characters).splitlines()

    splitter = SimpleNamespace(generate_sentences=generate_sentences)
    monkeypatch.setattr(text_to_stream, "_get_stream2sentence", lambda: splitter)
    return TextToAudioStream


@pytest.mark.parametrize("failure", ["false", "exception"])
def test_fallback_tries_each_engine_once_per_sentence(stream_for_engines, failure):
    attempts = []
    counts = Counter()
    completed = []

    class Engine(_PCMEngine):
        def __init__(self, name):
            self.name = name

        def synthesize(self, text, sentence_count=0):
            attempts.append((self.name, text))
            counts[text] += 1
            if text == "Unavailable.":
                # Let the unfixed worker exit if it revisits an engine.
                if counts[text] == 4:
                    for event in stream.abort_events:
                        event.set()
                if failure == "exception":
                    raise RuntimeError("provider unavailable")
                return False
            return super().synthesize(text, sentence_count)

    stream = stream_for_engines([Engine("first"), Engine("second"), Engine("third")])
    stream.feed("Unavailable.\nNext sentence.").play(
        buffer_threshold_seconds=0, on_sentence_synthesized=completed.append
    )
    stream.feed("Next playback.").play(on_sentence_synthesized=completed.append)

    assert attempts == [
        ("first", "Unavailable."),
        ("second", "Unavailable."),
        ("third", "Unavailable."),
        ("third", "Next sentence."),
        ("third", "Next playback."),
    ]
    assert completed == ["Next sentence.", "Next playback."]
    assert not stream.is_playing()


def test_successful_fallback_stays_active(stream_for_engines):
    attempts = []

    class Unavailable(_PCMEngine):
        def synthesize(self, text, sentence_count=0):
            attempts.append(text)
            return False

    fallback = _PCMEngine()
    stream = stream_for_engines([Unavailable(), fallback])
    completed = []
    stream.feed("First.\nSecond.").play(
        buffer_threshold_seconds=0, on_sentence_synthesized=completed.append
    )

    assert attempts == ["First."]
    assert completed == ["First.", "Second."]
    assert stream.engine is fallback


def test_cancelled_attempt_does_not_switch_engine(stream_for_engines):
    started = Event()
    cancelled = []

    class Interrupted(_PCMEngine):
        def synthesize(self, text, sentence_count=0):
            abort = stream.abort_events[0]
            started.set()
            cancelled.append(abort.wait(timeout=2))
            return False

    primary = Interrupted()
    stream = stream_for_engines([primary, _PCMEngine()])
    completed = []
    stream.feed("First.").play_async(on_sentence_synthesized=completed.append)
    did_start = started.wait(timeout=2)
    stream.stop()

    assert did_start
    assert cancelled == [True]
    assert completed == []
    assert stream.engine is primary
    assert not stream.is_playing()
