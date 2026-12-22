#!/usr/bin/env python
"""
Simple OmniVoice inline emotion test for RealtimeTTS.

- Loads emotion reference WAVs from: ears_emotional_speaker11/
  (EARS dataset, CC BY-NC 4.0, non-commercial use only; see the README there)
- Registers each one as an inline tag
- Speaks one single tagged block of text

Run from repo root or tests folder:
    python tests/omnivoice_emotions.py
"""

from pathlib import Path
from RealtimeTTS import TextToAudioStream, OmniVoiceEngine, OmniVoiceVoice
from RealtimeTTS.qwen_emotions import build_emotion_entries


BASE_DIR = Path(__file__).resolve().parent / "ears_emotional_speaker11"
LANGUAGE = "en"

# The transcripts are shared with the Qwen emotion demo.
REFERENCES = {entry.name: entry for entry in build_emotion_entries(BASE_DIR)}

# Demo text to synthesize with inline emotion tags
DEMO_TEXT = (
    "[neutral] Hello. I am online and ready to help you with whatever strange chaos you brought me today. "
    "[anger] Do not blame the server again. Look at this mess and tell me with a straight face that this was a good idea. "
    "[disgust] Ew, no. This code is straight-up repulsive, like someone let a raccoon loose in the repo with a keyboard and a grudge. "
    "[disappointment] I really thought this version would work. We tested it for a week, and it still fell over on the first click. "
    "[sadness] Some bugs do not just break code. They break the tiny bit of hope we were still holding onto. "
    "[distress] Move now. Save everything, close the window, and do not give this situation one more second to get worse. "
    "[realization] Wait, now I see it. The bug was hiding in the one place we swore we had already checked. "
    "[pride] We found it, we fixed it, and every single test is green. I am really proud of what we built here. "
    "[cuteness] Aww, look at that tiny little commit. Just one line, and it fixes everything. "
    "[desire] Mmm, now I want a warm slice of chocolate cake and a whole evening without a single alert. "
    "[adoration] Thank you for staying with me through all of this. You are the best person I could have debugged with."
)


def make_voice(name: str) -> OmniVoiceVoice:
    reference = REFERENCES[name]
    wav_path = Path(reference.ref_audio)
    if not wav_path.exists():
        raise FileNotFoundError(f"Missing file: {wav_path}")

    return OmniVoiceVoice(
        name=name,
        ref_audio=str(wav_path),
        ref_text=reference.ref_text,
        language=LANGUAGE,
    )


if __name__ == "__main__":
    base_voice = make_voice("neutral")

    engine = OmniVoiceEngine(
        voice=base_voice,
        num_steps_schedule=[48, 64],
        debug=True,
    )

    stream = TextToAudioStream(engine)

    stream.add_pause("pause", duration=0.5)

    for name in REFERENCES:
        stream.add_voice(name, make_voice(name))

    text = DEMO_TEXT

    print("\n--- TAGGED DEMO TEXT ---\n")
    print(text)
    print("\n--- START ---\n")

    stream.feed(text).play(
        # log_synthesized_text=True,
        fast_sentence_fragment=False,
        force_first_fragment_after_words=9999,
        minimum_sentence_length=20,
        minimum_first_fragment_length=20,
        comma_silence_duration=0.12,
        sentence_silence_duration=0.25,
        default_silence_duration=0.15,
    )

    engine.shutdown()
    print("\nDone.")
