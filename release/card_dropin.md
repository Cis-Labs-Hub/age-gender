{{front_matter}}

# {{repo_name}}

Speaker age and gender estimation from speech, Apache-2.0. A {{layers}}-layer wav2vec2-large-robust model
({{params}}16 kHz input) with exactly the layout, class code and outputs of
[`{{audeering_id}}`](https://huggingface.co/{{audeering_id}}): replace the model id in existing code and it runs
unchanged. It returns an age estimate (0 to 1, × 100 = years) and probabilities for **female, male and child**,
plus the pooled 1024-d embedding. It was trained only on openly licensed speech: {{data_summary}}.
{{headline_sentence}}

| | |
|---|---|
| Drop-in for | [`{{audeering_id}}`](https://huggingface.co/{{audeering_id}}) (same tensor names and shapes, same outputs) |
| Training and evaluation code | [{{github}}]({{github}}) |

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


model_name = "{{repo_id}}"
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

{{common}}
---

**Cis Labs**: Independent AI research lab: open models for speech and text, built for every language.
[huggingface.co/Cis-Labs](https://huggingface.co/Cis-Labs) · [github.com/Cis-Labs-Hub](https://github.com/Cis-Labs-Hub)
