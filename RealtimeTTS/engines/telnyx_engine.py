import base64
import json
import logging
import os
import time
from typing import Union
from urllib.parse import urlencode

import pyaudio
import requests
from websockets.exceptions import InvalidStatus, WebSocketException
from websockets.sync.client import connect

from .base_engine import BaseEngine

# First two bytes of an MPEG layer III frame, for MPEG 1, 2 and 2.5
MP3_FRAME_STARTS = (
    b"\xff\xfb", b"\xff\xfa", b"\xff\xf3", b"\xff\xf2", b"\xff\xe3", b"\xff\xe2",
)


class TelnyxVoice:
    def __init__(self, voice_id, name="", language="", gender="", provider=""):
        self.voice_id = voice_id
        self.name = name
        self.language = language
        self.gender = gender
        self.provider = provider

    def __repr__(self):
        return f"{self.name} ({self.voice_id})"


class TelnyxEngine(BaseEngine):
    """
    Telnyx text-to-speech engine for RealtimeTTS.

    Streams raw 16-bit PCM from the Telnyx WebSocket API, so playback starts
    while the rest of the sentence is still generating.

    API Docs: https://developers.telnyx.com/docs/voice/tts/websocket-streaming
    """

    def __init__(
        self,
        api_key: str = None,
        voice: str = "Minimax.speech-2.8-turbo.English_radiant_girl",
        sample_rate: int = 24000,
        language: str = None,
        voice_settings: dict = None,
        base_url: str = "https://api.telnyx.com",
        timeout: float = 30,
        debug: bool = False,
    ):
        """
        Initializes a Telnyx realtime text to speech engine object.

        Args:
            api_key (str, optional): Telnyx API key. Defaults to TELNYX_API_KEY env var.
            voice (str, optional): Voice id in Provider.Model.VoiceId format, see get_voices().
                Defaults to "Minimax.speech-2.8-turbo.English_radiant_girl".
            sample_rate (int, optional): PCM sample rate. The accepted values depend
                on the provider of the voice. Defaults to 24000.
            language (str, optional): Language code, for providers that accept one.
            voice_settings (dict, optional): Provider-specific settings such as
                {"speed": 1.1} for Minimax voices.
            base_url (str, optional): API base URL.
            timeout (float, optional): Seconds to wait for the connection and for
                each message from the server. Defaults to 30.
            debug (bool, optional): If True, prints debugging information.
        """
        self.api_key = api_key or os.environ.get("TELNYX_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Telnyx API key is required. Provide it via api_key parameter "
                "or TELNYX_API_KEY environment variable."
            )

        self.voice = voice
        self.sample_rate = sample_rate
        self.language = language
        self.voice_settings = voice_settings
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.debug = debug

    def post_init(self):
        self.engine_name = "telnyx"

    def get_stream_info(self):
        """
        Returns the PyAudio stream configuration for Telnyx audio
        (raw 16-bit mono PCM at the configured sample rate).

        Returns:
            tuple: (format, channels, sample_rate)
        """
        return pyaudio.paInt16, 1, self.sample_rate

    def _speech_url(self):
        params = {
            "voice": self.voice,
            "audio_format": "linear16",
            "sample_rate": self.sample_rate,
        }
        if self.language:
            params["language"] = self.language
        # http:// becomes ws:// and https:// becomes wss://
        base_url = self.base_url.replace("http", "ws", 1)
        return f"{base_url}/v2/text-to-speech/speech?{urlencode(params)}"

    def _receive(self, connection):
        """
        Waits for the next server message.

        Returns:
            dict: The message, or None if synthesis was stopped while waiting.
        """
        deadline = time.monotonic() + self.timeout
        while not self.stop_synthesis_event.is_set():
            try:
                return json.loads(connection.recv(timeout=0.05))
            except TimeoutError:
                if time.monotonic() > deadline:
                    raise
        return None

    def synthesize(self, text: str, sentence_count: int = 0) -> bool:
        """
        Synthesizes text to audio stream.

        Args:
            text (str): Text to synthesize.
            sentence_count (int): The count of sentences synthesized so far, used for tracking progress.

        Returns:
            bool: True if the whole sentence was queued, False otherwise, so engine fallbacks can take over.
        """
        super().synthesize(text, sentence_count)

        if self.debug:
            print(f"Telnyx synthesizing: \"{text}\"")

        # A single space opens the session and an empty string ends it.
        start = {"text": " "}
        if self.voice_settings:
            start["voice_settings"] = self.voice_settings
        messages = (start, {"text": text}, {"text": ""})

        start_time = time.time()
        leftover = b""
        queued = False

        try:
            with connect(
                self._speech_url(),
                additional_headers={"Authorization": f"Bearer {self.api_key}"},
                open_timeout=self.timeout,
                close_timeout=1,
                max_size=None,
            ) as connection:
                for message in messages:
                    connection.send(json.dumps(message))

                while True:
                    message = self._receive(connection)
                    if message is None:
                        return False

                    if message.get("error"):
                        logging.error(f"Telnyx TTS error: {message['error']}")
                        return False

                    if message.get("audio"):
                        # Keep whole 16-bit samples in every chunk
                        chunk = leftover + base64.b64decode(message["audio"])
                        if not queued and chunk.startswith((b"ID3",) + MP3_FRAME_STARTS):
                            logging.error(
                                f"Telnyx voice {self.voice} returned MP3 instead of PCM. "
                                "Use a voice that streams PCM."
                            )
                            return False
                        cut = len(chunk) - (len(chunk) % 2)
                        leftover = chunk[cut:]
                        if cut:
                            if not queued and self.debug:
                                print(f"Telnyx time to first chunk: {time.time() - start_time:.2f} seconds")
                            self.queue.put(chunk[:cut])
                            queued = True

                    if message.get("isFinal"):
                        break

            if not queued:
                logging.error("Telnyx TTS returned no audio")
            return queued

        except InvalidStatus as e:
            status = e.response.status_code
            if status == 401:
                reason = "check the API key"
            elif status == 403:
                reason = (
                    f"check that voice {self.voice} exists, is available over WebSocket "
                    f"and supports a sample rate of {self.sample_rate}"
                )
            else:
                reason = (e.response.body or b"").decode("utf-8", errors="replace")
            logging.error(f"Telnyx TTS connection rejected with HTTP {status}: {reason}")
            return False
        except (WebSocketException, OSError, ValueError) as e:
            logging.error(f"Telnyx TTS request error: {e!r}")
            return False

    def get_voices(self):
        """
        Retrieves the voices available to this API key.

        Returns:
            list: List of TelnyxVoice objects.
        """
        try:
            response = requests.get(
                f"{self.base_url}/v2/text-to-speech/voices",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return [
                TelnyxVoice(
                    voice_id=v["id"],
                    name=v.get("name") or "",
                    language=v.get("language") or "",
                    gender=v.get("gender") or "",
                    provider=v.get("provider") or "",
                )
                for v in response.json()["voices"]
            ]
        except requests.exceptions.RequestException as e:
            logging.error(f"Telnyx voices request error: {e}")
            return []

    def set_voice(self, voice: Union[str, TelnyxVoice]):
        """
        Sets the voice to be used for speech synthesis.

        Args:
            voice (Union[str, TelnyxVoice]): Voice id or TelnyxVoice object.
        """
        if isinstance(voice, TelnyxVoice):
            self.voice = voice.voice_id
        else:
            self.voice = voice

    def set_voice_parameters(self, **voice_parameters):
        """
        Sets voice parameters for synthesis.

        Supported keys: language, voice_settings
        """
        for key in ("language", "voice_settings"):
            if key in voice_parameters:
                setattr(self, key, voice_parameters[key])
