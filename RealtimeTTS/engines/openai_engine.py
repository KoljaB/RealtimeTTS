from .base_engine import BaseEngine
from openai import OpenAI
from typing import Union
import pyaudio
import time
import warnings
from datetime import date
from os import getenv

# ANSI escape codes for colors
COLOR_GREEN = "\033[92m"   # Green for text messages
COLOR_YELLOW = "\033[93m"  # Yellow for time messages
COLOR_WHITE = "\033[97m"   # White for all else
COLOR_RESET = "\033[0m"

OPENAI_RETIRED_MODELS = {
    "tts-1": date(2027, 1, 6),
    "tts-1-hd": date(2027, 1, 6),
    "gpt-4o-mini-tts": date(2027, 1, 6)
}
OPENAI_API_HOST = "api.openai.com"

def openai_retirement_date(model: str):
    """
    Returns the date OpenAI shuts down 'model' on its own API, or None.

    Dated snapshots like "gpt-4o-mini-tts-2025-12-15" share the date of their base model.
    """
    if model in OPENAI_RETIRED_MODELS:
        return OPENAI_RETIRED_MODELS[model]
    for name, shutdown in OPENAI_RETIRED_MODELS.items():
        if model.startswith(name + "-20"):
            return shutdown
    return None

class OpenAIVoice:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"{self.name}"

class OpenAIEngine(BaseEngine):
    def __init__(
            self,
            model: str = "tts-1",
            voice: str = "nova",
            instructions: str = None,
            debug: bool = False,
            speed: float = None,
            response_format: str = "mp3",
            timeout: float = None,
            api_key: str = getenv("OPENAI_API_KEY"),
            api_url: str = None
        ):
        """
        Initializes an OpenAI realtime text to speech engine object.

        Args:
            model (str, optional): The model to use for speech synthesis.
            OpenAI shuts down tts-1, tts-1-hd and gpt-4o-mini-tts on its own API on January 6, 2027;
            a FutureWarning is raised when one of them is used against api.openai.com. OpenAI-compatible servers
            selected with api_url are not affected.
              Available models: gpt-4o-mini-tts, tts-1-hd and tts-1. Defaults to "tts-1".
            voice (str, optional): The voice to use for speech synthesis.
              Available voices: "alloy", "ash", "coral", "echo", "fable", "onyx", "nova", "sage", "shimmer"
              Defaults to "nova".
            instructions (str, optional): Instructions to guide speech synthesis.
            debug (bool, optional): If True, prints debugging information.
            speed (float, optional): Optional speech speed for synthesis.
            response_format (str, optional): Audio format for the response. Only "mp3" and "pcm" are allowed.
            timeout (float, optional): Timeout for the API call in seconds.
            api_key (str, optional): Your OpenAI API key. If unspecified, uses the OPENAI_API_KEY environment variable.
            api_url (str, optional): Base URL of an OpenAI-compatible API, including its version path.
              If unspecified, the SDK uses OPENAI_BASE_URL or the standard OpenAI endpoint.
        """
        self.voices = ["alloy", "ash", "coral", "echo", "fable", "onyx", "nova", "sage", "shimmer"]
        self.model = model
        self.voice = voice
        self.instructions = instructions
        self.debug = debug
        self.speed = speed

        # Validate response_format
        if response_format.lower() not in ["mp3", "pcm"]:
            raise ValueError("response_format must be either 'mp3' or 'pcm'")
        self.response_format = response_format.lower()

        self.timeout = timeout

        self.client = OpenAI(api_key=api_key, base_url=api_url)
        # Assuming queue is defined elsewhere or should be initialized
        self.queue = None
        self._warn_if_model_retired()

    def _uses_openai_api(self) -> bool:
        """
        True when requests go to OpenAI itself rather than a compatible server.
        """
        return self.client.base_url.host == OPENAI_API_HOST

    def _warn_if_model_retired(self):
        """Warns when a model OpenAI shuts down is used against OpenAI's own API."""
        shutdown = openai_retirement_date(self.model)
        if shutdown is None or not self._uses_openai_api():
            return
        when = f"{shutdown:%B} {shutdown.day}, {shutdown.year}"
        if date.today() >= shutdown:
            status = f'OpenAI shut down the "{self.model}" model on {when}; requests that use it fail.'
        else:
            status = f'OpenAI will shut down the "{self.model}" model on {when}; requests that use it will fail.'
        warnings.warn(
            f"{status} See https://developers.openai.com/api/docs/deprecations. "
            "OpenAI-compatible servers selected with api_url are not affected.",
            FutureWarning,
            # Point at the user's OpenAIEngine(...) call: this method, __init__,
            # then BaseInitMeta.__call__ sit in between.
            stacklevel=4,
        )

    def set_instructions(self, instructions: str):
        """
        Sets the instructions to be used for speech synthesis.

        Args:
            instructions (str): The instructions to be used for speech synthesis.
        """
        self.instructions = instructions

    def post_init(self):
        self.engine_name = "openai"
        self.requires_streaming_decode = self.response_format == "mp3"

    def get_stream_info(self):
        """
        Returns the PyAudio stream configuration information suitable
        for OpenAI Engine.

        Returns:
            tuple: A tuple containing the audio format, number of channels,
              and the sample rate.
              For "pcm" response_format, returns (pyaudio.paInt16, 1, 24000).
              For "mp3", returns (pyaudio.paCustomFormat, 1, 24000);
              TextToAudioStream continuously decodes it to mono PCM at that rate.
        """
        if self.response_format == "pcm":
            return pyaudio.paInt16, 1, 24000
        else:
            return pyaudio.paCustomFormat, 1, 24000

    def synthesize(self, text: str, sentence_count: int = 0) -> bool:
        """
        Synthesizes text to audio stream.

        Args:
            text (str): Text to synthesize.
            sentence_count (int): The count of sentences synthesized so far, used for tracking progress.

        Returns:
            bool: True if successful, False otherwise.
        """
        super().synthesize(text, sentence_count)

        if self.debug:
            print(f"Synthesizing text: \"{COLOR_GREEN}{text}{COLOR_RESET}\"")

        start_time = time.time()
        first_token_printed = False

        # Build parameters for the API call
        params = {
            "model": self.model,
            "voice": self.voice,
            "input": text,
            "instructions": self.instructions,
            "response_format": self.response_format
        }
        if self.speed is not None:
            params["speed"] = self.speed
        if self.timeout is not None:
            params["timeout"] = self.timeout

        pending_pcm = b""
        with self.client.audio.speech.with_streaming_response.create(**params) as response:
            for data in response.iter_bytes():
                if self.stop_synthesis_event.is_set():
                    return False
                if self.response_format == "pcm":
                    # HTTP chunks can end halfway through a 16-bit sample.
                    data = pending_pcm + data
                    complete = len(data) - len(data) % 2
                    pending_pcm = data[complete:]
                    data = data[:complete]
                if not data:
                    continue
                if not first_token_printed:
                    elapsed = time.time() - start_time
                    if self.debug:
                        print(f"Time to first audio token: {COLOR_YELLOW}{elapsed:.2f}{COLOR_RESET} seconds.")
                    first_token_printed = True
                self.queue.put(data)

        if self.stop_synthesis_event.is_set():
            return False
        if pending_pcm:
            raise ValueError("OpenAI audio response ended with an incomplete PCM sample")
        return True

    def get_voices(self):
        """
        Retrieves the installed voices available for the OpenAI TTS engine.
        """
        voice_objects = []
        for voice in self.voices:
            voice_objects.append(OpenAIVoice(voice))
        return voice_objects

    def set_voice(self, voice: Union[str, object]):
        """
        Sets the voice to be used for speech synthesis.

        Args:
            voice (Union[str, OpenAIVoice]): The voice to be used for speech synthesis.
        """
        if isinstance(voice, OpenAIVoice):
            self.voice = voice.name
        else:
            installed_voices = self.get_voices()
            for installed_voice in installed_voices:
                if voice in installed_voice.name:
                    self.voice = installed_voice.name

    def set_voice_parameters(self, **voice_parameters):
        """
        Sets the voice parameters to be used for speech synthesis.

        Args:
            **voice_parameters: The voice parameters to be used for speech synthesis.
        """
        pass
