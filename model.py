"""Cis Labs age/gender model: weight-compatible with the audeering age/gender layout.

Drop-in contract (checked 2026-11-30 against the audeering model card snippet and
config.json of audeering/wav2vec2-large-robust-{24,6}-ft-age-gender, plus the
safetensors header of their checkpoints, read with HTTP range requests):

* backbone ``wav2vec2.*``: a stock ``Wav2Vec2Model`` (large-robust config: hidden 1024,
  16 heads, ``do_stable_layer_norm``, ``feat_extract_norm=layer``, ``conv_bias``) with 24
  or 6 transformer layers. ``wav2vec2.masked_spec_embed`` is present. The positional
  conv uses the *legacy* weight-norm names ``pos_conv_embed.conv.weight_g/weight_v``.
* ``age``  = ModelHead(1): dropout -> dense(H,H) -> tanh -> dropout -> out_proj(H,1).
* ``gender`` = ModelHead(3): same, out_proj(H,3).
* pooling: ``torch.mean(last_hidden_state, dim=1)``, no attention mask.
* outputs ``(pooled[H], age_raw, softmax(gender))``. ``age_raw`` is a *plain linear*
  output (no sigmoid), trained against age/100, so it is "approximately 0..1".
  Gender order is ``[female, male, child]`` (config id2label 0/1/2).
* 16 kHz input, ``Wav2Vec2FeatureExtractor(do_normalize=True)``.

Optional auxiliary head (for ``AutoModelForAudioClassification`` consumers such as LocalAI):
``projector`` Linear(H, classifier_proj_size) and ``classifier`` Linear(proj, 4) with the
exact names/shapes of ``Wav2Vec2ForSequenceClassification``. Its 4 logits are
``[age_raw, female_logit, male_logit, child_logit]`` (LocalAI reads ``flat[0]*100`` as
years and ``softmax(flat[1:4])`` as gender). Because Wav2Vec2ForSequenceClassification is
linear after pooling (projector -> mean -> classifier), this head is a *linear* readout of
the same pooled features; it cannot reproduce the tanh heads exactly, so it is trained
jointly and evaluated separately.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Config,
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

GENDER_LABELS = ("female", "male", "child")
AUX_LABELS = ("age", "female", "male", "child")


class ModelHead(nn.Module):
    """Same layout and key names as audeering's ModelHead (dense / out_proj)."""

    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features):
        x = self.dropout(features)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class CisAgeGenderModel(Wav2Vec2PreTrainedModel):
    """Training/eval model. Its state dict is a superset of audeering's layout.

    ``config.cis_aux_head`` (bool, default True) adds the projector/classifier aux head.
    """

    def __init__(self, config: Wav2Vec2Config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, 3)
        self.has_aux = bool(getattr(config, "cis_aux_head", True))
        if self.has_aux:
            self.projector = nn.Linear(config.hidden_size, config.classifier_proj_size)
            self.classifier = nn.Linear(config.classifier_proj_size, len(AUX_LABELS))
        self.post_init()

    def freeze_feature_encoder(self):
        self.wav2vec2.feature_extractor._freeze_parameters()

    def pool(self, hidden_states, attention_mask=None):
        """Mean over time. With no mask this is exactly the card's ``torch.mean(h, 1)``.

        With a sample-level ``attention_mask`` (padded training batches) padded frames are
        excluded, which equals the unmasked mean of the unpadded clip at inference time.
        """
        if attention_mask is None:
            return torch.mean(hidden_states, dim=1)
        frame_mask = self.wav2vec2._get_feature_vector_attention_mask(
            hidden_states.shape[1], attention_mask
        ).to(hidden_states.dtype)
        denom = frame_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (hidden_states * frame_mask.unsqueeze(-1)).sum(dim=1) / denom

    def forward(self, input_values, attention_mask=None, return_logits=False):
        """Card-compatible call: ``model(x) -> (pooled, age_raw, gender_softmax)``.

        ``return_logits=True`` returns a dict with pre-softmax gender logits and the aux
        head's 4 logits (used by train.py / eval.py).
        """
        out = self.wav2vec2(input_values, attention_mask=attention_mask)
        pooled = self.pool(out[0], attention_mask)
        age = self.age(pooled)
        gender_logits = self.gender(pooled)
        if not return_logits:
            return pooled, age, torch.softmax(gender_logits, dim=1)
        res = {"pooled": pooled, "age": age.squeeze(-1), "gender_logits": gender_logits}
        if self.has_aux:
            res["aux_logits"] = self.classifier(self.projector(pooled))
        return res


def tiny_config(**overrides) -> Wav2Vec2Config:
    """Small random config with the large-robust *structure* (for CPU unit tests)."""
    kw = dict(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=[32] * 7,
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_bias=True,
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        classifier_proj_size=8,
        vocab_size=32,
        final_dropout=0.1,
        id2label={0: "female", 1: "male", 2: "child"},
        label2id={"female": 0, "male": 1, "child": 2},
    )
    kw.update(overrides)
    return Wav2Vec2Config(**kw)


def config_from_base(base="facebook/wav2vec2-large-robust", num_hidden_layers=24, **overrides):
    """Config for fine-tuning: the base config plus audeering's head-related fields."""
    cfg = Wav2Vec2Config.from_pretrained(base)
    cfg.num_hidden_layers = num_hidden_layers
    cfg.final_dropout = 0.1
    cfg.classifier_proj_size = 256
    cfg.use_weighted_layer_sum = False
    cfg.vocab_size = 32
    cfg.id2label = {0: "female", 1: "male", 2: "child"}
    cfg.label2id = {"female": 0, "male": 1, "child": 2}
    cfg.cis_aux_head = True
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg
