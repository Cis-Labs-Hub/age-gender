# age-gender

Training recipe, evaluation harness and release tooling for
[`Cis-Labs/wav2vec2-large-robust-24-age-gender`](https://huggingface.co/Cis-Labs/wav2vec2-large-robust-24-age-gender):
speaker age and gender estimation from speech, Apache-2.0, trained only on openly licensed speech.

The model keeps the exact layout, class code and outputs of
[`audeering/wav2vec2-large-robust-24-ft-age-gender`](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender)
(age as a linear output on years/100, softmax over female / male / child, pooled 1024-d embedding), so code written for
that model runs unchanged with the model id replaced. The architecture, objective and output layout follow audeering's
paper ([arXiv 2306.16962](https://arxiv.org/abs/2306.16962)); what is new here is the data (Common Voice 27.0 in six
languages, VCTK, speechocean762 for children, LibriTTS-R for gender) and the evaluation.

## Results

Held-out speakers (none seen in training), 33,943 clips, every model scored by `eval.py` on the same clips at batch
size 1 in fp32. Full tables: [`results/eval_tables.md`](results/eval_tables.md), per-group breakdowns in the
[model card](cards/wav2vec2-large-robust-24-age-gender.md).

| Model | Licence | Age MAE (years) | Age decade accuracy | Adult female/male accuracy | Child recall |
|---|---|---:|---:|---:|---:|
| **Cis-Labs/wav2vec2-large-robust-24-age-gender** | Apache-2.0 | **6.95** | **43.8%** | **97.7%** | **92.5%** |
| audeering/wav2vec2-large-robust-24-ft-age-gender | CC-BY-NC-SA-4.0 | 9.68 | 33.9% | 96.1% | 18.0% |
| audeering/wav2vec2-large-robust-6-ft-age-gender | CC-BY-NC-SA-4.0 | 9.32 | 35.0% | 96.7% | 16.5% |

| Age MAE by source (years) | Clips | This model | audeering 24L | audeering 6L |
|---|---:|---:|---:|---:|
| Common Voice 27.0 (ca, de, en, es, fr, ja) | 32,306 | **7.00** | 9.71 | 9.32 |
| VCTK | 192 | 5.19 | **3.63** | 4.82 |
| speechocean762 (includes children) | 480 | **4.56** | 9.76 | 10.88 |

How to read this comparison:

- **It is in-domain for this model.** The test speakers are new, but they come from the same corpora and recording
  conditions as the training data. audeering trained on other corpora (aGender, Common Voice, TIMIT, VoxCeleb2), so
  part of the gap is domain match. On VCTK, audeering 24L has the lower age error.
- **audeering may have seen some test speakers.** Their training data includes part of Common Voice, so their Common
  Voice rows may be optimistic.
- **Children come from one corpus.** The child class is learned from speechocean762 alone (Mandarin-L1 children
  reading English); expect lower child recall elsewhere.
- **Age labels are coarse.** Common Voice ages are self-reported decade brackets mapped to midpoints, so even a perfect
  model has several years of error on those clips.

audeering's checkpoints were run for evaluation only; their weights and outputs are not redistributed.

## Pipeline

```
run_cv_fetch.sh   Common Voice 27.0 (Mozilla Data Collective) for ca, de, en, es, fr, ja: streams each tarball once
                  (cv_fetch.py), keeps up to 40 labelled clips per speaker (>= 2 up-votes, 1-10 s), resumable
prep_data.py      + VCTK 0.92, speechocean762, LibriTTS-R; speaker-disjoint train / val / test splits; label mapping
                  (Common Voice brackets -> midpoints; child = under 13); 16 kHz shards + manifest.json (provenance,
                  licences, split fractions)
train.py          facebook/wav2vec2-large-robust, 24 layers; CCC loss on age/100 + cross-entropy on 3-way gender,
                  auxiliary linear head (not shipped); decade x gender re-weighting; 6 s random crops; frozen CNN
                  encoder; bf16, gradient checkpointing; resumable
export_layout.py  writes audeering's repo layout (custom AgeGenderModel class; safetensors + pytorch_model.bin;
                  legacy weight_g / weight_v names), checked by test_loaders.py against every known consumer loader
eval.py           held-out head-to-head; tables by source, language, age decade and gender label
release/          card rendering from eval files (every number recomputed from predictions), publishing with an
                  allow-list, CPU end-to-end test with a tiny random model (test_release.py)
run_full.sh       the full chain as run for the release (prep -> train -> export -> eval)
```

The released run: one NVIDIA L4 (Google Colab), 18,719 steps at batch size 32 (2.97 epochs over 201,688 clips,
292.8 h of audio), 6.4 hours. Hyperparameters are in the model card and in `train.py`'s defaults.

## Reproducing

Common Voice is not redistributable here. Create a Mozilla Data Collective account, accept the Common Voice 27.0 terms
for the six locales, and request a download URL per locale (`POST /datasets/{id}/download`); `cv_fetch.py` takes that
URL. The other sources download from public mirrors inside `prep_data.py`.

```bash
pip install torch transformers soundfile pandas pyarrow numpy scipy
python test_loaders.py                      # CPU: layout contract against the consumer loaders
python release/test_release.py --work /tmp/ag-test   # CPU: tiny end-to-end run (data, train, export, eval, cards)
# on a GPU machine with the Common Voice URLs in place:
bash run_full.sh
```

## Licence

Code: Apache-2.0 ([LICENSE](LICENSE)). The model class follows audeering's
[MIT-licensed how-to](https://github.com/audeering/w2v2-age-gender-how-to). Data licences and attributions:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

**Cis Labs**: independent AI research lab. Open models for speech and text, built for every language.
[huggingface.co/Cis-Labs](https://huggingface.co/Cis-Labs) · [github.com/Cis-Labs-Hub](https://github.com/Cis-Labs-Hub)
