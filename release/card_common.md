## Results

Held-out test speakers, scored the same way for every model (protocol below). Gender UAR is the unweighted average of
the female, male and child recalls (argmax over all three classes); adult female/male accuracy ignores the child
column. Child metrics come from speechocean762, the only source with children.

{{results_headline}}

{{comparison_note}}

### By source

{{results_by_source}}

### By language (Common Voice)

{{results_by_language}}

### By age

Common Voice clips are grouped by the midpoint of their self-reported bracket (see Label definitions).

{{results_by_decade}}

### By gender label

Within a single-label group, recall is the share of clips predicted as that label.

{{results_by_gender}}

## Training data

{{train_recipe}}

{{data_table}}

Common Voice ({{cv_version}}) by locale:

{{cv_locale_table}}

Provenance:

{{provenance_list}}

Common Voice audio was obtained from the Mozilla Data Collective under its terms; no Common Voice audio or clip-level
data is redistributed with this model. Speakers are used only through their self-reported demographic labels.

## Label definitions

- **Age** target in years. VCTK and speechocean762 give exact ages. Common Voice gives self-reported brackets,
  mapped to these midpoints:

{{label_table}}

- **Gender** classes are `female`, `male` and `child`. **Child = {{child_rule}}**, regardless of sex. Only
  speechocean762 has speakers that young (Common Voice's youngest bracket, `teens`, starts at 13), so every child
  example comes from that one corpus.
- Common Voice gender is self-reported. Only the binary values are used as gender targets ({{cv_gender_values}});
  clips with any other value are kept for age with the gender loss masked. LibriTTS-R clips carry a gender label only.

## Evaluation protocol

{{protocol_facts}}

## Limitations

- **Labels are self-reported and coarse.** Common Voice ages are decade-wide brackets, so even a perfect model has a
  few years of age error on those clips. Perceived and actual age differ; the model estimates how old a voice sounds.
- {{age_bias_txt}}
- **Thin child data.** The child class is learned from speechocean762 alone: Mandarin-L1 children reading English.
  Expect lower child recall for other languages, accents and recording setups.
- **Binary gender.** The model predicts female, male or child from acoustic cues. It does not identify gender
  identity, and voices that do not fit those categories will be assigned one of them anyway.
- **Languages and accents outside training** ({{languages_txt}} speech; read speech much more than conversation)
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

Data attribution: {{attribution}}

