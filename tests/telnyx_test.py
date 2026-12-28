"""
Telnyx TTS test for RealtimeTTS.

Requirements:
    pip install realtimetts[telnyx]

Set your API key:
    export TELNYX_API_KEY=your_key_here  (Linux/Mac)
    set TELNYX_API_KEY=your_key_here     (Windows)
"""

import time
from RealtimeTTS import TextToAudioStream, TelnyxEngine


def dummy_generator():
    yield "Hey guys! These here are realtime spoken sentences using Telnyx streaming. "
    yield "This should arrive in chunks and be played immediately."


if __name__ == "__main__":
    engine = TelnyxEngine(debug=True)

    start_time = time.time()

    def on_audio_stream_start():
        print(f"<TTFT> {time.time() - start_time:.2f}s")

    stream = TextToAudioStream(engine, on_audio_stream_start=on_audio_stream_start)
    stream.feed(dummy_generator()).play(log_synthesized_text=True)

    engine.shutdown()
