# Third-party notices

The code in this repository is Apache-2.0. The model it trains uses the third-party material below.

## Base model

- `facebook/wav2vec2-large-robust` (Hsu et al., Interspeech 2021), Apache-2.0.

## Model class

- The `AgeGenderModel` / `ModelHead` classes follow audeering's
  [w2v2-age-gender-how-to](https://github.com/audeering/w2v2-age-gender-how-to) (MIT) and the paper
  "Speech-based Age and Gender Prediction with Transformers" (Burkhardt et al., 2023, arXiv 2306.16962).
  audeering's model weights (CC-BY-NC-SA-4.0) were used for evaluation only and are not part of this work.

## Training data

| Source | Licence | Obtained from |
|---|---|---|
| Common Voice 27.0, scripted speech (cv-corpus-27.0-2026-09-11), locales ca, de, en, es, fr, ja; Mozilla Foundation and contributors (Ardila et al., LREC 2020) | CC0-1.0 | Mozilla Data Collective, under its terms |
| CSTR VCTK Corpus 0.92, Centre for Speech Technology Research, University of Edinburgh (Yamagishi et al., 2019), doi:10.7488/ds/2645 | CC-BY-4.0 | Hugging Face mirror `kth-tmh/vctk` (mic1) |
| speechocean762 (Zhang et al., Interspeech 2021), OpenSLR SLR101 | CC-BY-4.0 | `mispeech/speechocean762` |
| LibriTTS-R (Koizumi et al., Interspeech 2023), derived from LibriTTS / LibriSpeech / LibriVox | CC-BY-4.0 | `mythicinfinity/libritts_r`; speaker sex from LibriSpeech `SPEAKERS.TXT` (OpenSLR 12) |

No audio, transcripts or clip-level data from these sources is redistributed in this repository. Speakers are used only
through their self-reported (Common Voice) or corpus-documented (VCTK, speechocean762, LibriSpeech) demographic labels.
