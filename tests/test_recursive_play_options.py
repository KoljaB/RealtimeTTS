"""Text fed while play() runs is played with the options play() was called with."""

import wave

from RealtimeTTS import TextToAudioStream
from tests.test_text_to_stream_alignment import _FakePyAudio, _PCMEngine
import RealtimeTTS.stream_player as stream_player


def test_text_fed_during_play_keeps_the_play_options(monkeypatch):
    monkeypatch.setattr(stream_player.pyaudio, "PyAudio", _FakePyAudio)
    stream = TextToAudioStream(_PCMEngine(), tokenizer="rule-based")
    fragments = []
    tokenized = []

    def before_sentence_synthesized(sentence):
        fragments.append(sentence)
        if len(fragments) == 1:
            # The first sentence has been read, so these go to the recursive play() call
            stream.feed("Second reply arrives. ")
            stream.feed("Third part follows.")

    def tokenize_sentences(text):
        tokenized.append(text)
        return [text]

    stream.feed("First reply here.").play(
        before_sentence_synthesized=before_sentence_synthesized,
        tokenize_sentences=tokenize_sentences,
        minimum_sentence_length=1,
        minimum_first_fragment_length=1,
    )

    assert fragments == ["First reply here.", "Second reply arrives.", "Third part follows."]
    assert any(text.startswith("Third part") for text in tokenized)


def test_text_fed_during_play_is_appended_to_the_wav_file(monkeypatch, tmp_path):
    monkeypatch.setattr(stream_player.pyaudio, "PyAudio", _FakePyAudio)
    engine = _PCMEngine()
    closed_at_stop = []
    stream = TextToAudioStream(
        engine,
        tokenizer="rule-based",
        on_audio_stream_stop=lambda: closed_at_stop.append(stream.wf is None),
    )
    wav_path = str(tmp_path / "speech.wav")
    fragments = []

    def before_sentence_synthesized(sentence):
        fragments.append(sentence)
        if len(fragments) == 1:
            stream.feed("Second reply arrives. ")
            stream.feed("Third part follows.")

    stream.feed("First reply here.").play(
        before_sentence_synthesized=before_sentence_synthesized,
        output_wavfile=wav_path,
        muted=True,
        minimum_sentence_length=1,
        minimum_first_fragment_length=1,
    )

    with wave.open(wav_path, "rb") as wav_file:
        assert len(fragments) == 3
        assert wav_file.getnframes() == len(fragments) * engine.sample_rate
    assert closed_at_stop == [True]


def test_wav_file_follows_a_fallback_engine_with_another_sample_rate(monkeypatch, tmp_path):
    class FailingEngine(_PCMEngine):
        def synthesize(self, text, sentence_count=0):
            return False

    monkeypatch.setattr(stream_player.pyaudio, "PyAudio", _FakePyAudio)
    failing, fallback = FailingEngine(), _PCMEngine()
    failing.sample_rate = fallback.sample_rate // 2
    stream = TextToAudioStream([failing, fallback], tokenizer="rule-based")
    wav_path = str(tmp_path / "speech.wav")
    fragments = []

    def before_sentence_synthesized(sentence):
        fragments.append(sentence)
        if len(fragments) == 1:
            stream.feed("Second reply arrives. ")
            stream.feed("Third part follows.")

    stream.feed("First reply here.").play(
        before_sentence_synthesized=before_sentence_synthesized,
        output_wavfile=wav_path,
        muted=True,
        minimum_sentence_length=1,
        minimum_first_fragment_length=1,
    )

    with wave.open(wav_path, "rb") as wav_file:
        assert wav_file.getframerate() == fallback.sample_rate
        assert wav_file.getnframes() == 2 * fallback.sample_rate
