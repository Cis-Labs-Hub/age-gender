---
license: apache-2.0
base_model: facebook/wav2vec2-large-robust
pipeline_tag: audio-classification
library_name: transformers
language:
- en
- ca
- de
- es
- fr
- ja
datasets:
- kth-tmh/vctk
- mispeech/speechocean762
- mythicinfinity/libritts_r
tags:
- audio
- speech
- wav2vec2
- age-estimation
- gender-classification
- speaker-age
- speaker-gender
- audeering-compatible
- voice-detect
model-index:
- name: wav2vec2-large-robust-24-age-gender
  results:
  - task:
      type: audio-classification
      name: Speaker age and gender estimation
    dataset:
      name: "Held-out speakers, all sources"
      type: cis-labs-age-gender-test
      split: test
    metrics:
    - type: mae
      name: Age MAE (years)
      value: 6.95
    - type: accuracy
      name: Age decade accuracy
      value: 0.4377
    - type: recall
      name: Gender UAR (macro recall)
      value: 0.958
    - type: accuracy
      name: Adult female/male accuracy
      value: 0.9773
    - type: recall
      name: Child recall
      value: 0.925
  - task:
      type: audio-classification
      name: Speaker age and gender estimation
    dataset:
      name: "Common Voice 27.0 (scripted speech) (cv-corpus-27.0-2026-09-11), held-out speakers"
      type: common_voice
      split: test
    metrics:
    - type: mae
      name: Age MAE (years)
      value: 7.0
    - type: accuracy
      name: Age decade accuracy
      value: 0.4358
    - type: recall
      name: Gender UAR (macro recall)
      value: 0.9772
    - type: accuracy
      name: Adult female/male accuracy
      value: 0.9782
  - task:
      type: audio-classification
      name: Speaker age and gender estimation
    dataset:
      name: "VCTK 0.92, held-out speakers"
      type: kth-tmh/vctk
      split: test
    metrics:
    - type: mae
      name: Age MAE (years)
      value: 5.19
    - type: accuracy
      name: Age decade accuracy
      value: 0.4896
    - type: recall
      name: Gender UAR (macro recall)
      value: 0.9904
    - type: accuracy
      name: Adult female/male accuracy
      value: 0.9896
  - task:
      type: audio-classification
      name: Speaker age and gender estimation
    dataset:
      name: "speechocean762, held-out speakers"
      type: mispeech/speechocean762
      split: test
    metrics:
    - type: mae
      name: Age MAE (years)
      value: 4.56
    - type: accuracy
      name: Age decade accuracy
      value: 0.5479
    - type: recall
      name: Gender UAR (macro recall)
      value: 0.7493
    - type: accuracy
      name: Adult female/male accuracy
      value: 0.9214
    - type: recall
      name: Child recall
      value: 0.925
  - task:
      type: audio-classification
      name: Speaker age and gender estimation
    dataset:
      name: "LibriTTS-R, held-out speakers"
      type: mythicinfinity/libritts_r
      split: test
    metrics:
    - type: recall
      name: Gender UAR (macro recall)
      value: 0.9656
    - type: accuracy
      name: Adult female/male accuracy
      value: 0.9627
---

# wav2vec2-large-robust-24-age-gender

Speaker age and gender estimation from speech, Apache-2.0. A 24-layer wav2vec2-large-robust model
(318M parameters, 16 kHz input) with exactly the layout, class code and outputs of
[`audeering/wav2vec2-large-robust-24-ft-age-gender`](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender): replace the model id in existing code and it runs
unchanged. It returns an age estimate (0 to 1, × 100 = years) and probabilities for **female, male and child**,
plus the pooled 1024-d embedding. It was trained only on openly licensed speech: Common Voice (CC0-1.0, 6 languages), VCTK (CC-BY-4.0), speechocean762 (CC-BY-4.0, the source of the child class) and LibriTTS-R (CC-BY-4.0, gender only).
On 33,943 held-out clips from 5,053 speakers that were not used in training, this model's age error is **6.95 years** (mean absolute error), its adult female/male accuracy is **97.7%** and it recognises **92.5%** of child clips (audeering 24L: 9.68 years, 96.1%, 18.0%; audeering 6L: 9.32 years, 96.7%, 16.5%). The test speakers come from the same corpora as the training data, so read the comparison with the note under the results table. Full breakdowns by source, language, age and gender are below.

| | |
|---|---|
| Drop-in for | [`audeering/wav2vec2-large-robust-24-ft-age-gender`](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender) (same tensor names and shapes, same outputs) |
| Training and evaluation code | [https://github.com/Cis-Labs-Hub/age-gender](https://github.com/Cis-Labs-Hub/age-gender) |

## Usage

The model uses the `AgeGenderModel` class from audeering's model card and
[MIT-licensed how-to](https://github.com/audeering/w2v2-age-gender-how-to), with one change: `self.post_init()`
replaces `self.init_weights()`. On transformers 5, a class that calls `init_weights()` fails in `from_pretrained` with
`AttributeError: ... 'all_tied_weights_keys'`, for any checkpoint, audeering's included. `post_init()` works on
transformers 4.x and 5.x. Code that keeps `init_weights()` still loads this model on transformers 4.x.

```python
import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

class ModelHead(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features, **kwargs):
        x = self.dropout(features)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)

class AgeGenderModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, 3)
        self.post_init()  # was self.init_weights(); see above

    def forward(self, input_values):
        hidden_states = self.wav2vec2(input_values)[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits_age = self.age(hidden_states)
        logits_gender = torch.softmax(self.gender(hidden_states), dim=1)
        return hidden_states, logits_age, logits_gender

model_name = "Cis-Labs/wav2vec2-large-robust-24-age-gender"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = AgeGenderModel.from_pretrained(model_name).eval()

def process_func(x: np.ndarray, sampling_rate: int = 16000, embeddings: bool = False) -> np.ndarray:
    """x: float32 mono audio at 16 kHz. Returns [[age, female, male, child]] or the 1024-d embedding."""
    y = processor(x, sampling_rate=sampling_rate)["input_values"][0].reshape(1, -1)
    with torch.no_grad():
        hidden, age, gender = model(torch.from_numpy(y))
    out = hidden if embeddings else torch.hstack([age, gender])
    return out.numpy()

signal = np.zeros((1, 16000), dtype=np.float32)
print(process_func(signal))  # [[age/100, p_female, p_male, p_child]]
```

Multiply the first value by 100 for years. The age output is a plain linear value (no sigmoid), so it can fall slightly
outside 0 to 1. Feed one clip at a time, as above: the model mean-pools over time without an attention mask, so zero
padding in a batch changes the result.

The checkpoint ships as both `model.safetensors` and `pytorch_model.bin`, with the positional-convolution weight norm
stored under the legacy names `weight_g` / `weight_v` like the original, so the same files load in pipelines that pass
`use_safetensors=False` (data-juicer) and in [voice-detect.cpp](https://github.com/localai-org/voice-detect.cpp)'s GGUF
converter (`config.id2label` is `female, male, child`, the order the gender head uses).

The custom heads do not load through `AutoModelForAudioClassification` or `pipeline("audio-classification")`; use the
class above, as with the original.

## Results

Held-out test speakers, scored the same way for every model (protocol below). Gender UAR is the unweighted average of
the female, male and child recalls (argmax over all three classes); adult female/male accuracy ignores the child
column. Child metrics come from speechocean762, the only source with children.

| Model | Age MAE (years) ↓ | Age decade accuracy ↑ | Gender UAR ↑ | Adult female/male accuracy ↑ | Child recall ↑ | Child precision ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **This model** | **6.95** | **43.8%** | **95.8%** | **97.7%** | **92.5%** | **73.7%** |
| [audeering 24L](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender) † | 9.68 | 33.9% | 69.8% | 96.1% | 18.0% | 11.0% |
| [audeering 6L](https://huggingface.co/audeering/wav2vec2-large-robust-6-ft-age-gender) † | 9.32 | 35.0% | 69.5% | 96.7% | 16.5% | 14.0% |

† audeering checkpoints evaluated for comparison only; CC-BY-NC-SA weights, not redistributed. They were run with the class from their model card on exactly the same clips, at batch size 1 in fp32. Their training data includes part of Common Voice ([arXiv 2306.16962](https://arxiv.org/abs/2306.16962)), so some of our held-out Common Voice speakers may be in their training set; their Common Voice rows may be optimistic. In the other direction, our test speakers are new but come from the same corpora and recording conditions as our training data, while audeering trained on other corpora (aGender, Common Voice, TIMIT, VoxCeleb2): this comparison is in-domain for this model and partly out-of-domain for theirs, and part of the gap is domain match. VCTK, where audeering 24L has the lower age error, is the clearest example that the gap is not uniform.

### By source

| Group | Clips | Speakers | Age MAE: this model | Age MAE: audeering 24L | Age MAE: audeering 6L | Gender UAR: this model | Gender UAR: audeering 24L | Gender UAR: audeering 6L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Common Voice | 32,306 | 4,846 | **7.00** | 9.71 | 9.32 | **97.7%** | 95.6% | 96.0% |
| VCTK | 192 | 24 | 5.19 | **3.63** | 4.82 | 99.0% | **100.0%** | 99.0% |
| speechocean762 | 480 | 60 | **4.56** | 9.76 | 10.88 | **74.9%** | 64.9% | 64.0% |
| LibriTTS-R | 965 | 123 | – | – | – | **96.6%** | 96.1% | 95.9% |
| All held-out clips | 33,943 | 5,053 | **6.95** | 9.68 | 9.32 | **95.8%** | 69.8% | 69.5% |

### By language (Common Voice)

| Group | Clips | Speakers | Age MAE: this model | Age MAE: audeering 24L | Age MAE: audeering 6L | Gender UAR: this model | Gender UAR: audeering 24L | Gender UAR: audeering 6L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Catalan (`ca`) | 5,147 | 719 | **7.03** | 9.83 | 9.65 | **98.2%** | 97.7% | 97.1% |
| German (`de`) | 3,192 | 477 | **7.43** | 9.66 | 9.12 | **97.4%** | 96.2% | 97.3% |
| English (`en`) | 14,144 | 2,345 | **6.97** | 10.05 | 9.57 | **97.0%** | 94.8% | 95.4% |
| Spanish (`es`) | 2,892 | 519 | **6.86** | 9.44 | 9.28 | **97.1%** | 95.6% | 95.5% |
| French (`fr`) | 3,186 | 486 | **7.87** | 10.32 | 10.13 | **97.0%** | 96.8% | 96.1% |
| Japanese (`ja`) | 3,745 | 516 | **6.05** | 7.98 | 7.44 | **98.8%** | 95.0% | 96.3% |

### By age

Common Voice clips are grouped by the midpoint of their self-reported bracket (see Label definitions).

| Group | Clips | Speakers | Age MAE: this model | Age MAE: audeering 24L | Age MAE: audeering 6L | Gender UAR: this model | Gender UAR: audeering 24L | Gender UAR: audeering 6L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–9 | 160 | 20 | **1.82** | 13.09 | 14.73 | **96.9%** | 22.5% | 20.6% |
| 10–19 | 3,496 | 531 | **5.27** | 8.75 | 10.38 | **86.6%** | 58.6% | 60.0% |
| 20–29 | 13,553 | 2,060 | **5.85** | 8.53 | 8.01 | **97.9%** | 95.2% | 96.1% |
| 30–39 | 6,004 | 905 | **7.55** | 10.69 | 9.06 | **97.8%** | 97.3% | 97.0% |
| 40–49 | 4,480 | 665 | **8.22** | 11.26 | 10.20 | **98.8%** | 98.4% | 97.9% |
| 50–59 | 3,242 | 460 | **9.44** | 10.83 | 10.83 | **98.0%** | 97.5% | 96.4% |
| 60–69 | 1,357 | 202 | **9.45** | 9.81 | 11.76 | 98.1% | **98.5%** | 97.9% |
| 70–79 | 473 | 67 | **8.75** | 11.41 | 14.15 | **98.3%** | 97.9% | 98.0% |
| 80–89 | 20 | 3 | **5.66** | 14.13 | 14.21 | **100.0%** | **100.0%** | **100.0%** |
| 90+ | 5 | 1 | **32.68** | 52.90 | 46.48 | **100.0%** | **100.0%** | **100.0%** |

### By gender label

Within a single-label group, recall is the share of clips predicted as that label.

| Group | Clips | Speakers | Age MAE: this model | Age MAE: audeering 24L | Age MAE: audeering 6L | Recall: this model | Recall: audeering 24L | Recall: audeering 6L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| female | 9,471 | 1,361 | **6.85** | 8.09 | 8.80 | **97.2%** | 96.4% | 95.4% |
| male | 22,324 | 3,361 | **7.04** | 10.32 | 9.55 | **97.7%** | 95.0% | 96.6% |
| child | 200 | 25 | **2.25** | 14.25 | 15.05 | **92.5%** | 18.0% | 16.5% |
| unknown | 1,948 | 309 | **6.98** | 9.41 | 8.61 | – | – | – |

## Training data

Fine-tuned from `facebook/wav2vec2-large-robust` (first 24 transformer layers) with the recipe of audeering's paper: Adam at lr 0.0001 (linear schedule, 500 warm-up steps), batch size 32, 2.97 epochs, best validation checkpoint at step 18,719; CCC loss on age/100 plus cross-entropy on the 3-way gender label; random 6.0 s crops; CNN feature encoder frozen; decade x gender cells re-weighted with power 0.5. An auxiliary linear head on the same pooled features is trained jointly (loss weight 0.5) and is not part of this checkpoint.

| Source | Licence | Labels used | Train clips | Train speakers | Train hours | Test clips | Test speakers |
|---|---|---|---:|---:|---:|---:|---:|
| [Common Voice 27.0 (scripted speech)](https://commonvoice.mozilla.org) | CC0-1.0 | self-reported age bracket and gender | 187,640 | 41,056 | 271.7 | 32,306 | 4,846 |
| [VCTK 0.92](https://doi.org/10.7488/ds/2645) | CC-BY-4.0 | exact age, female/male | 270 | 77 | 0.2 | 192 | 24 |
| [speechocean762](https://www.openslr.org/101/) | CC-BY-4.0 | exact age, female/male; under-13 speakers are the child class | 1,803 | 170 | 1.8 | 480 | 60 |
| [LibriTTS-R](https://www.openslr.org/141/) | CC-BY-4.0 | female/male only (LibriSpeech speaker metadata) | 11,975 | 1,041 | 19.1 | 965 | 123 |
| **Total** |  |  | **201,688** |  | **292.8** |  |  |

Common Voice (cv-corpus-27.0-2026-09-11) by locale:

| Locale | Train clips | Train speakers | Test clips | Test speakers |
|---|---:|---:|---:|---:|
| Catalan (`ca`) | 42,313 | 6,130 | 5,147 | 719 |
| German (`de`) | 16,909 | 4,131 | 3,192 | 477 |
| English (`en`) | 71,102 | 19,331 | 14,144 | 2,345 |
| Spanish (`es`) | 13,110 | 4,180 | 2,892 | 519 |
| French (`fr`) | 18,333 | 4,123 | 3,186 | 486 |
| Japanese (`ja`) | 25,873 | 4,221 | 3,745 | 516 |

Provenance:

- **Common Voice 27.0 (scripted speech)** (CC0-1.0): Mozilla Data Collective download (Common Voice scripted speech) cv-corpus-27.0-2026-09-11 locales=['ca', 'de', 'en', 'es', 'fr', 'ja']
- **VCTK 0.92** (CC-BY-4.0): VCTK 0.92, doi:10.7488/ds/2645, via hf:kth-tmh/vctk (mic1)
- **speechocean762** (CC-BY-4.0): speechocean762 (OpenSLR SLR101, CC-BY-4.0) via hf:mispeech/speechocean762 (train+test pooled, re-split by speaker)
- **LibriTTS-R** (CC-BY-4.0): hf:mythicinfinity/libritts_r + LibriSpeech SPEAKERS.TXT (https://www.openslr.org/resources/12/raw-metadata.tar.gz)

Common Voice audio was obtained from the Mozilla Data Collective under its terms; no Common Voice audio or clip-level
data is redistributed with this model. Speakers are used only through their self-reported demographic labels.

## Label definitions

- **Age** target in years. VCTK and speechocean762 give exact ages. Common Voice gives self-reported brackets,
  mapped to these midpoints:

| Common Voice `age` | Age target (years) |
|---|---:|
| `teens` | 16 |
| `twenties` | 24 |
| `thirties` | 34.5 |
| `fourties` | 44.5 |
| `fifties` | 54.5 |
| `sixties` | 64.5 |
| `seventies` | 74.5 |
| `eighties` | 84.5 |
| `nineties` | 92 |

- **Gender** classes are `female`, `male` and `child`. **Child = age < 13**, regardless of sex. Only
  speechocean762 has speakers that young (Common Voice's youngest bracket, `teens`, starts at 13), so every child
  example comes from that one corpus.
- Common Voice gender is self-reported. Only the binary values are used as gender targets (`male_masculine` → male, `male` → male, `female_feminine` → female, `female` → female);
  clips with any other value are kept for age with the gender loss masked. LibriTTS-R clips carry a gender label only.

## Evaluation protocol

- Test split `test`: speakers assigned by a salted hash of (source, speaker), so no test speaker appears in training or validation (test share by source: speechocean762 25%, VCTK 20%, other sources 10%).
- At most 8 clips per test speaker; clips are 1.0 to 10.0 s (longer clips keep their centre 10.0 s).
- Every model runs clip by clip at batch size 1 in float32, on the full stored clip, through the feature extractor with `do_normalize=True` and no attention mask: the way the consumers of these models call them.
- 33,943 test clips in total. Age metrics use clips with an age label, gender metrics clips with a gender label; Common Voice ages are bracket midpoints (table above).

## Limitations

- **Labels are self-reported and coarse.** Common Voice ages are decade-wide brackets, so even a perfect model has a
  few years of age error on those clips. Perceived and actual age differ; the model estimates how old a voice sounds.
- **Age estimates pull toward the middle.** On the test set, the mean signed age error (prediction minus label) is +4.4 years for speakers labelled 10–19 (3,456 clips) and -4.1 years for 80–89 (20 clips): young voices are estimated older and old voices younger, so treat estimates at the ends of the range with care. See the by-age table.
- **Thin child data.** The child class is learned from speechocean762 alone: Mandarin-L1 children reading English.
  Expect lower child recall for other languages, accents and recording setups.
- **Binary gender.** The model predicts female, male or child from acoustic cues. It does not identify gender
  identity, and voices that do not fit those categories will be assigned one of them anyway.
- **Languages and accents outside training** (English, Catalan, German, Spanish, French, Japanese speech; read speech much more than conversation)
  are less reliable. Noise, music, overlapping speakers, telephone bandwidth and very short clips (< 1 s) degrade
  all outputs.

## Intended use

Dataset curation and filtering (for example, selecting or balancing TTS training data by speaker age and gender),
aggregate analytics over many recordings, and research on speaker traits.

**Out of scope:** decisions about individuals (hiring, access, pricing, eligibility, law enforcement, age verification),
identifying or re-identifying speakers, and surveillance or covert profiling. Estimates can be wrong for any single
person and are systematically less accurate for groups that are under-represented in the training data.

## Citation

The architecture, output layout and training objective follow audeering's work:

```bibtex
@inproceedings{burkhardt2023speech,
  title     = {Speech-based Age and Gender Prediction with Transformers},
  author    = {Burkhardt, Felix and Wagner, Johannes and Wierstorf, Hagen and Eyben, Florian and Schuller, Bj{\"o}rn},
  booktitle = {Speech Communication; 15th ITG Conference},
  year      = {2023},
  note      = {arXiv:2306.16962}
}
@inproceedings{hsu2021robust,
  title     = {Robust wav2vec 2.0: Analyzing Domain Shift in Self-Supervised Pre-Training},
  author    = {Hsu, Wei-Ning and Sriram, Anuroop and Baevski, Alexei and Likhomanenko, Tatiana and Xu, Qiantong and
               Pratap, Vineel and Kahn, Jacob and Lee, Ann and Collobert, Ronan and Synnaeve, Gabriel and Auli, Michael},
  booktitle = {Interspeech},
  year      = {2021}
}
@inproceedings{ardila2020common,
  title     = {Common Voice: A Massively-Multilingual Speech Corpus},
  author    = {Ardila, Rosana and Branson, Megan and Davis, Kelly and Henretty, Michael and Kohler, Michael and
               Meyer, Josh and Morais, Reuben and Saunders, Lindsay and Tyers, Francis M. and Weber, Gregor},
  booktitle = {LREC},
  year      = {2020}
}
@misc{yamagishi2019vctk,
  title     = {CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)},
  author    = {Yamagishi, Junichi and Veaux, Christophe and MacDonald, Kirsten},
  publisher = {University of Edinburgh. The Centre for Speech Technology Research (CSTR)},
  year      = {2019},
  doi       = {10.7488/ds/2645}
}
@inproceedings{zhang2021speechocean762,
  title     = {speechocean762: An Open-Source Non-native English Speech Corpus For Pronunciation Assessment},
  author    = {Zhang, Junbo and Zhang, Zhiwen and Wang, Yongqing and Yan, Zhiyong and Song, Qiong and Huang, Yukai and
               Li, Ke and Povey, Daniel and Wang, Yujun},
  booktitle = {Interspeech},
  year      = {2021}
}
@inproceedings{koizumi2023librittsr,
  title     = {LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus},
  author    = {Koizumi, Yuma and Zen, Heiga and Karita, Shigeki and Ding, Yifan and Yatabe, Kohei and Morioka, Nobuyuki and
               Bacchiani, Michiel and Zhang, Yu and Han, Wei and Bapna, Ankur},
  booktitle = {Interspeech},
  year      = {2023}
}
```

Data attribution: Common Voice by the Mozilla Foundation and its contributors (Ardila et al., 2020), CC0-1.0; CSTR VCTK Corpus 0.92, Centre for Speech Technology Research, University of Edinburgh (Yamagishi et al., 2019), CC-BY-4.0; speechocean762 (Zhang et al., Interspeech 2021), OpenSLR SLR101, CC-BY-4.0; LibriTTS-R (Koizumi et al., Interspeech 2023), derived from LibriTTS / LibriSpeech / LibriVox, CC-BY-4.0.

---

**Cis Labs**: Independent AI research lab: open models for speech and text, built for every language.
[huggingface.co/Cis-Labs](https://huggingface.co/Cis-Labs) · [github.com/Cis-Labs-Hub](https://github.com/Cis-Labs-Hub)
