"""Telnyx protocol tests against a local WebSocket server; no request leaves the machine."""

import base64
import json
import logging
import threading
import time
from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("websockets")

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from RealtimeTTS._audio_backend import pyaudio
from RealtimeTTS.engines import telnyx_engine
from RealtimeTTS.engines.telnyx_engine import TelnyxEngine, TelnyxVoice

FINAL = {"audio": None, "text": "", "isFinal": True}


def _audio(data):
    return {"audio": base64.b64encode(data).decode(), "text": None, "isFinal": False}


class _Server:
    """Answers every session with the same frames once the client ended its input."""

    def __init__(self):
        self.frames = []
        self.status = None
        self.hold = False
        self.requests = []
        self.received = []
        self._server = serve(self._handle, "127.0.0.1", 0, process_request=self._process)
        self.url = f"http://127.0.0.1:{self._server.socket.getsockname()[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _process(self, connection, request):
        self.requests.append(request)
        if self.status:
            return connection.respond(self.status, "rejected")

    def _handle(self, connection):
        received = []
        self.received.append(received)
        while not received or received[-1]["text"] != "":
            received.append(json.loads(connection.recv()))
        for frame in self.frames:
            connection.send(json.dumps(frame))
        if self.hold:
            try:
                connection.recv()
            except ConnectionClosed:
                pass

    def close(self):
        self._server.shutdown()
        self._thread.join(5)


@pytest.fixture
def server():
    server = _Server()
    yield server
    server.close()


def _engine(server, **options):
    return TelnyxEngine(api_key="test-only-key", base_url=server.url, timeout=5, **options)


def _drain(engine):
    return [engine.queue.get_nowait() for _ in range(engine.queue.qsize())]


def test_streams_pcm_and_builds_request(server):
    server.frames = [_audio(b"\x01\x00\x02"), _audio(b"\x00\x03\x00"), FINAL]
    engine = _engine(
        server,
        voice="Provider.Model.Voice:Name",
        sample_rate=16000,
        language="de",
        voice_settings={"speed": 1.1},
    )

    assert engine.synthesize("Hello there.")

    assert _drain(engine) == [b"\x01\x00", b"\x02\x00\x03\x00"]
    assert engine.get_stream_info() == (pyaudio.paInt16, 1, 16000)
    assert engine.engine_name == "telnyx"
    assert server.received == [
        [
            {"text": " ", "voice_settings": {"speed": 1.1}},
            {"text": "Hello there."},
            {"text": ""},
        ]
    ]
    request = server.requests[0]
    url = urlsplit(request.path)
    assert url.path == "/v2/text-to-speech/speech"
    assert parse_qs(url.query) == {
        "voice": ["Provider.Model.Voice:Name"],
        "audio_format": ["linear16"],
        "sample_rate": ["16000"],
        "language": ["de"],
    }
    assert request.headers["Authorization"] == "Bearer test-only-key"


def test_optional_settings_are_omitted_by_default(server):
    server.frames = [_audio(b"\x01\x00"), FINAL]
    assert _engine(server).synthesize("Hello.")
    assert server.received[0][0] == {"text": " "}
    assert "language" not in server.requests[0].path


@pytest.mark.parametrize(
    "frames, message",
    [
        ([FINAL], "returned no audio"),
        ([{"error": "Error in audio response"}], "Error in audio response"),
        ([_audio(b"\xff\xf3\xc0\xc4"), FINAL], "returned MP3 instead of PCM"),
        ([_audio(b"ID3\x04"), FINAL], "returned MP3 instead of PCM"),
        ([], "ConnectionClosed"),
    ],
    ids=["no-audio", "error-frame", "mp3-frame", "mp3-tag", "closed-early"],
)
def test_failures_return_false_and_queue_nothing(server, caplog, frames, message):
    server.frames = frames
    engine = _engine(server)
    with caplog.at_level(logging.ERROR):
        assert engine.synthesize("Hello.") is False
    assert message in caplog.text
    assert _drain(engine) == []


@pytest.mark.parametrize("frames", [[{"error": "failed"}], []], ids=["error-frame", "closed-early"])
def test_incomplete_audio_is_a_failure(server, frames):
    server.frames = [_audio(b"\x01\x00"), *frames]
    engine = _engine(server)
    assert engine.synthesize("Hello.") is False
    assert _drain(engine) == [b"\x01\x00"]


@pytest.mark.parametrize(
    "status, message",
    [
        (HTTPStatus.UNAUTHORIZED, "check the API key"),
        (HTTPStatus.FORBIDDEN, "check that voice Bad.Voice exists"),
        (HTTPStatus.SERVICE_UNAVAILABLE, "rejected"),
    ],
)
def test_rejected_connection_explains_the_reason(server, caplog, status, message):
    server.status = status
    engine = _engine(server, voice="Bad.Voice")
    with caplog.at_level(logging.ERROR):
        assert engine.synthesize("Hello.") is False
    assert f"HTTP {status.value}" in caplog.text
    assert message in caplog.text
    assert "test-only-key" not in caplog.text


def test_unreachable_server_returns_false():
    engine = TelnyxEngine(api_key="test-only-key", base_url="http://127.0.0.1:1", timeout=1)
    assert engine.synthesize("Hello.") is False


def test_silent_server_times_out(server):
    server.hold = True
    engine = _engine(server)
    engine.timeout = 0.2
    assert engine.synthesize("Hello.") is False


def test_stop_ends_synthesis_and_the_next_sentence_works(server):
    server.frames = [_audio(b"\x01\x00")]
    server.hold = True
    engine = _engine(server)
    results = []
    worker = threading.Thread(target=lambda: results.append(engine.synthesize("First.")))
    worker.start()
    assert engine.queue.get(timeout=5) == b"\x01\x00"
    assert worker.is_alive()

    stopped_at = time.monotonic()
    engine.stop()
    worker.join(3)
    assert results == [False]
    assert time.monotonic() - stopped_at < 2

    server.frames = [_audio(b"\x02\x00"), FINAL]
    server.hold = False
    assert engine.synthesize("Second.")
    assert _drain(engine) == [b"\x02\x00"]


def test_api_key_comes_from_environment_and_is_required(monkeypatch):
    monkeypatch.setenv("TELNYX_API_KEY", "environment-key")
    assert TelnyxEngine().api_key == "environment-key"
    monkeypatch.delenv("TELNYX_API_KEY")
    with pytest.raises(ValueError, match="TELNYX_API_KEY"):
        TelnyxEngine()


def test_get_voices_and_voice_selection(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "voices": [
                    {"id": "A.B.one", "name": "One", "language": "en-US", "gender": "Female", "provider": "a"},
                    {"id": "C.two", "name": "Two", "gender": None},
                ]
            }

    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs["headers"]))
        return Response()

    monkeypatch.setattr(telnyx_engine.requests, "get", get)
    engine = TelnyxEngine(api_key="test-only-key")

    first, second = engine.get_voices()
    assert calls == [
        (
            "https://api.telnyx.com/v2/text-to-speech/voices",
            {"Authorization": "Bearer test-only-key"},
        )
    ]
    assert vars(first) == {
        "voice_id": "A.B.one", "name": "One", "language": "en-US", "gender": "Female", "provider": "a",
    }
    assert (second.language, second.gender, second.provider) == ("", "", "")

    engine.set_voice(second)
    assert engine.voice == "C.two"
    engine.set_voice("A.B.one")
    assert engine.voice == "A.B.one"


def test_get_voices_returns_empty_list_on_request_error(monkeypatch):
    def get(*args, **kwargs):
        raise telnyx_engine.requests.exceptions.ConnectionError("offline")

    monkeypatch.setattr(telnyx_engine.requests, "get", get)
    assert TelnyxEngine(api_key="test-only-key").get_voices() == []


def test_set_voice_parameters():
    engine = TelnyxEngine(api_key="test-only-key")
    engine.set_voice_parameters(language="es", voice_settings={"pitch": 1})
    assert engine.language == "es"
    assert engine.voice_settings == {"pitch": 1}


def test_engine_is_exported_from_both_packages():
    import RealtimeTTS
    from RealtimeTTS import engines

    assert RealtimeTTS.TelnyxEngine is engines.TelnyxEngine is TelnyxEngine
    assert RealtimeTTS.TelnyxVoice is engines.TelnyxVoice is TelnyxVoice
