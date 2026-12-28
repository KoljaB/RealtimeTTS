# Telnyx Engine

`TelnyxEngine` uses the Telnyx WebSocket text-to-speech API. Audio arrives as
raw 16-bit mono PCM while it is generated, so playback starts before the
sentence is finished.

## Install

```bash
pip install "realtimetts[telnyx]"
```

Set the API key in the environment or pass it to the constructor:

```powershell
$env:TELNYX_API_KEY = "..."
```

Keys are created at https://portal.telnyx.com.

## Minimal Use

```python
from RealtimeTTS import TextToAudioStream, TelnyxEngine


if __name__ == "__main__":
    engine = TelnyxEngine(voice="Minimax.speech-2.8-turbo.English_radiant_girl")
    stream = TextToAudioStream(engine)
    stream.feed("Hello from Telnyx.")
    stream.play()
```

## Source Notes

- Voice ids use the `Provider.Model.VoiceId` format. The default is
  `Minimax.speech-2.8-turbo.English_radiant_girl`.
- `get_voices()` returns the whole Telnyx catalog as
  `TelnyxVoice(voice_id, name, language, gender, provider)`. Some of those
  voices do not work with this engine: `Telnyx.Ultra` voices are not available
  over WebSocket, and `Telnyx.KokoroTTS` voices return MP3.
- `sample_rate` defaults to `24000`. The accepted values depend on the provider
  of the voice. For example, `AWS.Polly` voices need `16000`.
- `language` is passed on to providers that accept a language code.
- `voice_settings` is a dict of provider-specific settings, for example
  `{"speed": 1.1}` for Minimax voices.
- Every sentence uses its own WebSocket connection. `stream.stop()` closes it.
- API docs: https://developers.telnyx.com/docs/voice/tts/websocket-streaming

## Troubleshooting

- `Telnyx API key is required`: pass `api_key` or set `TELNYX_API_KEY`.
- `HTTP 401`: the API key is not valid.
- `HTTP 403`: the voice does not exist, is not available over WebSocket, or does
  not support the chosen `sample_rate`.
- `returned MP3 instead of PCM`: choose a voice that streams PCM.
