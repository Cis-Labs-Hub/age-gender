{{front_matter}}

# {{repo_name}}

Speaker age and gender estimation from speech, Apache-2.0, as a standard `Wav2Vec2ForSequenceClassification`. It
loads with `AutoModelForAudioClassification` (no custom code) and returns four values per clip:
**age** (× 100 = years) and logits for **female, male and child**. That is the layout LocalAI's speaker-recognition
backend parses, so this repo works there as its age/gender model. A {{layers}}-layer wav2vec2-large-robust model
({{params}}16 kHz input), trained only on openly licensed speech: {{data_summary}}.
{{headline_sentence}}

| | |
|---|---|
| audeering-compatible drop-in (custom `AgeGenderModel` class, voice-detect.cpp) | [`{{dropin_id}}`](https://huggingface.co/{{dropin_id}}) (same backbone, tanh heads) |
| {{other_layers}}-layer version | [`{{other_size_id}}`](https://huggingface.co/{{other_size_id}}) |
| Training and evaluation code | [{{github}}]({{github}}) |
| Try it in your browser | [{{space_url}}]({{space_url}}) |

The backbone is shared with the drop-in repo. The head here is the stock linear `projector` → mean → `classifier`
of `Wav2Vec2ForSequenceClassification`, trained jointly with the drop-in's heads; both are scored separately below.

## Usage

```python
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

model_id = "{{repo_id}}"
feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
model = AutoModelForAudioClassification.from_pretrained(model_id).eval()


def predict(wav: np.ndarray, sampling_rate: int = 16000) -> dict:
    """wav: float32 mono audio at 16 kHz, one clip at a time."""
    inputs = feature_extractor(wav, sampling_rate=sampling_rate, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits[0]            # [age, female, male, child]
    probs = torch.softmax(logits[1:4], dim=-1)
    return {"age": float(logits[0]) * 100, **dict(zip(["female", "male", "child"], probs.tolist()))}


print(predict(np.zeros(16000, dtype=np.float32)))
```

`logits[0]` is a regression output (age / 100, plain linear, so it can fall slightly outside 0 to 1); only
`logits[1:4]` are class logits. Run one clip per call: padding a batch changes the time-pooled features.

### `pipeline("audio-classification")`

The pipeline (and the Hub widget) applies one softmax over all four outputs, age included, so its default scores are
not meaningful for this model. Ask for the raw values and parse them:

```python
import torch
from transformers import pipeline

clf = pipeline("audio-classification", model="{{repo_id}}")
# wav: float32 mono at 16 kHz (a file path also works when ffmpeg is installed)
raw = {d["label"]: d["score"] for d in clf(wav, top_k=4, function_to_apply="none")}
age = raw["age"] * 100
probs = torch.softmax(torch.tensor([raw["female"], raw["male"], raw["child"]]), dim=0)
```

### LocalAI

LocalAI's `speaker-recognition` backend loads its age/gender model with `AutoModelForAudioClassification` and reads
`logits[0] × 100` as years and `softmax(logits[1:4])` as female / male / child, which is this repo's output. Age/gender
is off by default; enable it with the `age_gender_model` option in the model's YAML:

```yaml
backend: speaker-recognition
options:
  - age_gender_model:{{repo_id}}
```

{{onnx_section}}

{{common}}
---

**Cis Labs**: Independent AI research lab: open models for speech and text, built for every language.
[huggingface.co/Cis-Labs](https://huggingface.co/Cis-Labs) · [github.com/Cis-Labs-Hub](https://github.com/Cis-Labs-Hub)
