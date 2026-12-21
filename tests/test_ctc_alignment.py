from types import SimpleNamespace

import numpy as np
import pytest

from RealtimeTTS.alignment.ctc import ctc_forced_align, log_softmax
from RealtimeTTS.alignment.omniasr import OmniASRCTCAligner, normalize_omniasr_text


def _logits_for_path(path, vocab_size):
    logits = np.full((len(path), vocab_size), -8.0, dtype=np.float32)
    for frame, token_id in enumerate(path):
        logits[frame, token_id] = 8.0
    return logits


def test_ctc_forced_align_returns_token_spans():
    blank = 0
    a = 1
    b = 2
    logits = _logits_for_path([blank, a, a, blank, b, blank], vocab_size=3)

    spans = ctc_forced_align(log_softmax(logits), [a, b], blank_id=blank)

    assert [(span.token_id, span.start_frame, span.end_frame) for span in spans] == [
        (a, 1, 3),
        (b, 4, 5),
    ]


def test_ctc_forced_align_handles_repeated_tokens():
    blank = 0
    a = 1
    logits = _logits_for_path([blank, a, blank, a, blank], vocab_size=2)

    spans = ctc_forced_align(log_softmax(logits), [a, a], blank_id=blank)

    assert [(span.token_id, span.start_frame, span.end_frame) for span in spans] == [
        (a, 1, 2),
        (a, 3, 4),
    ]


def test_ctc_forced_align_backtracks_past_byte_sized_state_indices():
    # Distinct neighbors can skip a blank. Repeated tokens must visit it.
    targets = [1, 2, 2] * 50
    path = [1, 2, 0, 2] * 50
    logits = _logits_for_path(path, vocab_size=3)

    spans = ctc_forced_align(log_softmax(logits), targets)

    assert [span.token_id for span in spans] == targets
    assert [(span.start_frame, span.end_frame) for span in spans] == [
        (frame, frame + 1) for frame, token in enumerate(path) if token
    ]


def test_omniasr_backend_is_pinned_to_requested_model():
    aligner = OmniASRCTCAligner()

    assert aligner.model_id == "facebook/omniASR-CTC-300M"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello, world! It's 5.", "hello world it's 5"),
        ("नमस्ते, दुनिया।", "नमस्ते दुनिया"),
        ("ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ!", "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ"),
        ("வணக்கம்.", "வணக்கம்"),
        # The heart ends in a variation selector, which must not become a word.
        ("नमस्ते \u2764\ufe0f दुनिया", "नमस्ते दुनिया"),
    ],
)
def test_normalize_omniasr_text_keeps_vowel_signs(text, expected):
    assert normalize_omniasr_text(text) == expected


def test_omniasr_align_words_keeps_words_with_vowel_signs_whole(monkeypatch):
    text = "नमस्ते दुनिया"
    vocab = {character: index for index, character in enumerate(sorted(set(text)), 1)}
    pipeline = SimpleNamespace(
        token_encoder=lambda value: [vocab[character] for character in value],
        tokenizer=SimpleNamespace(
            vocab_info=SimpleNamespace(pad_idx=0, bos_idx=None, eos_idx=None)
        ),
    )
    path = pipeline.token_encoder(text)
    aligner = OmniASRCTCAligner(use_vad=False)
    monkeypatch.setattr(aligner, "_load_pipeline", lambda: pipeline)
    monkeypatch.setattr(
        aligner,
        "_compute_logits",
        lambda *args: _logits_for_path(path, len(vocab) + 1),
    )

    words = aligner.align_words(text, np.zeros(1600, dtype=np.float32), 16000)

    assert [word.word for word in words] == ["नमस्ते", "दुनिया"]
