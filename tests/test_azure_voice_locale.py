from datetime import timedelta
from unittest.mock import Mock
from xml.etree import ElementTree

import pytest

tts = pytest.importorskip("azure.cognitiveservices.speech")
pytest.importorskip("pyaudio")

from RealtimeTTS import AzureEngine, AzureVoice  # noqa: E402


@pytest.mark.parametrize("by_name", [False, True])
def test_set_voice_uses_the_selected_locale_in_ssml(monkeypatch, by_name):
    voice = AzureVoice(
        "Microsoft Server Speech Text to Speech Voice (de-DE, KatjaNeural)",
        "de-DE",
        "Female",
    )
    engine = AzureEngine(speech_key="test", service_region="westus")
    monkeypatch.setattr(engine, "get_voices", lambda: [voice])
    engine.set_voice("KatjaNeural" if by_name else voice)

    synthesizer = Mock()
    monkeypatch.setattr(tts, "SpeechSynthesizer", lambda **kwargs: synthesizer)
    result = synthesizer.speak_ssml_async.return_value.get.return_value
    result.reason = tts.ResultReason.SynthesizingAudioCompleted
    result.audio_duration = timedelta(seconds=1)

    assert engine.synthesize("Hallo")
    ssml = ElementTree.fromstring(synthesizer.speak_ssml_async.call_args.args[0])
    assert ssml.attrib["{http://www.w3.org/XML/1998/namespace}lang"] == voice.locale
    assert ssml[0].attrib["name"] == voice.full_name
