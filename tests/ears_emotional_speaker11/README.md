# EARS emotional recordings, speaker p011

The WAV files in this folder are recordings of a real person, not synthetic speech. They are unmodified copies of the 23 `emo_*_sentences.wav` files of speaker `p011` from the [EARS dataset](https://github.com/facebookresearch/ears_dataset) by Meta. Names, sizes and CRC32 checksums were compared with the published [`p011.zip`](https://github.com/facebookresearch/ears_dataset/releases/download/dataset/p011.zip) on 2026-12-22.

## License

The recordings are licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/), as stated in the [EARS license](https://github.com/facebookresearch/ears_dataset/blob/main/LICENSE). They are not covered by the license of the RealtimeTTS source code. Commercial use is not permitted.

The license covers the recordings, not the speaker's personality or voice rights. Please do not use them to impersonate the speaker.

## Attribution

Julius Richter, Yi-Chiao Wu, Steven Krenn, Simon Welker, Bunlong Lay, Shinji Watanabe, Alexander Richard, Timo Gerkmann: "EARS: An Anechoic Fullband Speech Dataset Benchmarked for Speech Enhancement and Dereverberation", Interspeech 2024, [arXiv:2406.06185](https://arxiv.org/abs/2406.06185).

## Use in this repository

Voice cloning references for the emotion demos `tests/faster_qwen_emotions.py` and `tests/omnivoice_emotions.py`, and the neutral reference that `--demo-voice` downloads.
