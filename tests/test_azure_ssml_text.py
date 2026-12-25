from datetime import timedelta
from unittest.mock import Mock
from xml.etree import ElementTree

import pytest

tts = pytest.importorskip("azure.cognitiveservices.speech")
pytest.importorskip("pyaudio")

from RealtimeTTS import AzureEngine  # noqa: E402

SSML_NS = "{http://www.w3.org/2001/10/synthesis}"


@pytest.mark.parametrize(
    "text",
    [
        "Tom & Jerry",
        "Is 3 < 5? Yes, and 7 > 2.",
        "AT&T moved the R&D team.",
        "She said \"hi\" & 'bye'.",
    ],
)
def test_synthesize_sends_text_with_xml_characters_as_valid_ssml(monkeypatch, text):
    engine = AzureEngine(speech_key="test", service_region="westus")

    synthesizer = Mock()
    monkeypatch.setattr(tts, "SpeechSynthesizer", lambda **kwargs: synthesizer)
    result = synthesizer.speak_ssml_async.return_value.get.return_value
    result.reason = tts.ResultReason.SynthesizingAudioCompleted
    result.audio_duration = timedelta(seconds=1)

    assert engine.synthesize(text)
    ssml = ElementTree.fromstring(synthesizer.speak_ssml_async.call_args.args[0])
    prosody = ssml.find(f".//{SSML_NS}prosody")
    assert prosody.text.strip() == text
