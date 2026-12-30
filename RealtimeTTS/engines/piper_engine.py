import os
import wave
import tempfile
import pyaudio
import shutil
import subprocess
import json
from typing import Optional
from .base_engine import BaseEngine
from queue import Queue


class PiperVoice:
    """
    Represents a Piper voice configuration.

    Args:
        model_file (str): Path to the Piper ONNX model (.onnx).
        config_file (Optional[str]): Path to the Piper JSON configuration file (.json).
                                     If not provided, it will be derived by appending ".json" to model_file.
        speaker_id (Optional[int]): Speaker ID for a multi-speaker model. If omitted,
                                    Piper uses its default speaker.
    """
    def __init__(self, model_file: str, config_file: Optional[str] = None,
                 speaker_id: Optional[int] = None):
        self.model_file = model_file
        self.speaker_id = speaker_id
        if config_file is None:
            # If the .json file exists, assume we should use it.
            possible_json = f"{model_file}.json"
            self.config_file = possible_json if os.path.isfile(possible_json) else None
        else:
            self.config_file = config_file

    def __repr__(self):
        return (
            f"PiperVoice(model_file={self.model_file}, "
            f"config_file={self.config_file}, speaker_id={self.speaker_id})"
        )


class PiperEngine(BaseEngine):
    """
    A real-time text-to-speech engine that uses the Piper command-line tool.
    """

    def __init__(self, 
                 piper_path: Optional[str] = None, 
                 voice: Optional[PiperVoice] = None,
                 debug: bool = False):
        """
        Initializes the Piper text-to-speech engine.

        Args:
            piper_path (Optional[str]): Full path to the piper executable. 
                                        If not provided, checks the PIPER_PATH environment variable. 
                                        If that's not set, defaults to 'piper.exe'.
            voice (Optional[PiperVoice]): A PiperVoice instance with the model and optional config.
        """
        # If piper_path is None, check environment variable or default to 'piper.exe'.
        if piper_path is None:
            env_path = os.environ.get("PIPER_PATH")
            self.piper_path = env_path if env_path else "piper.exe"
        else:
            self.piper_path = piper_path

        self.voice = voice
        self.debug = debug
        self.queue = Queue()
        self.post_init()

    def post_init(self):
        self.engine_name = "piper"

    def _get_sample_rate_from_config(self) -> int:
        """
        Reads the sample rate from the Piper voice configuration file.
        
        Returns:
            int: Sample rate from config, or 16000 as fallback
        """
        if not self.voice or not self.voice.config_file:
            return 16000
        
        try:
            with open(self.voice.config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
                return config.get('audio', {}).get('sample_rate', 16000)
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            return 16000

    def get_stream_info(self):
        """
        Returns PyAudio stream configuration for Piper.

        Returns:
            tuple: (format, channels, rate)
        """
        sample_rate = self._get_sample_rate_from_config()
        return pyaudio.paInt16, 1, sample_rate

    def synthesize(self, text: str, sentence_count: int = 0) -> bool:
        """
        Synthesizes text to audio stream.

        Args:
            text (str): Text to synthesize.
            sentence_count (int): The count of sentences synthesized so far, used for tracking progress.

        Returns:
            bool: True if Piper produced audio and it was queued.
        """
        super().synthesize(text, sentence_count)

        if not self.voice:
            print("No voice set. Please provide a PiperVoice configuration.")
            return False

        # Build the argument list for Piper (no shell piping).
        # If piper_path is on the PATH, you can use just "piper". Otherwise, use the full path.
        cmd_list = [
            self.piper_path,
            "-m", self.voice.model_file,
            "--output-raw",
        ]
        
        # If a JSON config file is available, add it BEFORE --output-raw for proper parameter loading.
        if self.voice.config_file:
            cmd_list.extend(["-c", self.voice.config_file])

        if self.voice.speaker_id is not None:
            cmd_list.extend(["--speaker", str(self.voice.speaker_id)])
        
        # Add --output-raw last to ensure config parameters are applied first
        cmd_list.append("--output-raw")

        # Debug: show the exact command (helpful for troubleshooting)
        if self.debug:
            print(f"Running Piper with args: {cmd_list}")

        try:
            # Pass the text via STDIN directly to Piper.
            result = subprocess.run(
                cmd_list,
                input=text.encode("utf-8"),  # Piper reads from STDIN
                capture_output=True,
                check=True,              # Raises CalledProcessError on non-zero exit
                shell=False              # No shell means no special quoting issues
            )
            # Piper can exit successfully without writing any PCM. Let the
            # stream try the next engine instead of reporting a silent success.
            if not result.stdout:
                return False

            self.queue.put(result.stdout)

            return True

        except FileNotFoundError:
            print(f"Error: Piper executable not found at '{self.piper_path}'.")
            return False
        except subprocess.CalledProcessError as e:
            # Piper returned an error code; show the stderr output for troubleshooting.
            print(f"Error running Piper: {e.stderr.decode('utf-8', errors='replace')}")
            return False

    def set_voice(self, voice: PiperVoice):
        """
        Sets the Piper voice to be used for speech synthesis.

        Args:
            voice (PiperVoice): The voice configuration.
        """
        self.voice = voice

    def get_voices(self):
        """
        Piper doesn't provide a way to list available voices in the same sense as other engines.
        This method returns an empty list.

        Returns:
            list: Empty list.
        """
        return []
