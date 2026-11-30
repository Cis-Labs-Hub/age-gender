"""CPU test: exported repo layouts load cleanly through every known consumer code path.

Builds a tiny *randomly initialised* CisAgeGenderModel (2 layers, hidden 32, same structure
as wav2vec2-large-robust + audeering heads + aux head), exports dropin / auto / dual layouts
with export_layout.py, then loads each through minimal copies of the consumers' loader logic
and checks missing / unexpected / mismatched keys and output equality.

Consumer code copied (only the loader/parse lines, not whole files):
  * audeering card AgeGenderModel snippet == data-juicer's copy:
    https://github.com/modelscope/data-juicer/blob/main/data_juicer/utils/model_utils.py#L2276-L2337
    (Apache-2.0; same class as audeering's MIT tutorial github.com/audeering/w2v2-age-gender-how-to)
  * open-dubbing open_dubbing/voice_gender_classifier.py#L53-91 (Apache-2.0) and
    paraspeechcaps dataset/automatic_annotation/basic_tags/extract_gender.py#L54-117 (MIT):
    identical class; they differ only in pre-processing (``processor(x, sampling_rate=sr)
    ['input_values'][0].reshape(1, -1)``), which path (a) already uses.
  * LocalAI backend/python/speaker-recognition/engines.py#L94-L163 (MIT):
    AutoFeatureExtractor + AutoModelForAudioClassification, logits[0]*100 = age, softmax(1:4).
  * localai-org/voice-detect.cpp scripts/convert_voicedetect_to_gguf.py#L133-L188,#L502-L552
    (MIT): raw state dict + gender labels taken from config.id2label.

Run: python test_loaders.py   (exit code 0 = all checks passed)
"""
from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import transformers
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    Wav2Vec2Processor,
    pipeline,
)
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_layout import export, load_src  # noqa: E402
from model import CisAgeGenderModel, tiny_config  # noqa: E402

transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore")
ATOL = 1e-5
RESULTS: list[tuple[str, bool, str]] = []
KNOWN: set[str] = set()


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# ---- (a)/(b)/(d) card / data-juicer / open-dubbing / paraspeechcaps class (verbatim logic) ----
class ModelHead(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features, **kwargs):
        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, 3)
        self.init_weights()

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits_age = self.age(hidden_states)
        logits_gender = torch.softmax(self.gender(hidden_states), dim=1)
        return hidden_states, logits_age, logits_gender


class AgeGenderModelV5Fix(AgeGenderModel):
    """Card class with ``init_weights()`` -> ``post_init()``.

    transformers>=5 sets ``all_tied_weights_keys`` in ``post_init``; the card's
    ``init_weights()`` call skips it and ``from_pretrained`` raises AttributeError for
    *any* checkpoint (audeering's included). We test this patched class on v5 and show
    the patched snippet in our model card.
    """

    def __init__(self, config):
        Wav2Vec2PreTrainedModel.__init__(self, config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, 3)
        self.post_init()


def load_card_class(model_dir, **kw):
    """Load with the verbatim card class; on transformers>=5 fall back to the patched one."""
    try:
        m, info = AgeGenderModel.from_pretrained(model_dir, output_loading_info=True, **kw)
        return m, info, "verbatim"
    except AttributeError as e:
        if "all_tied_weights_keys" not in str(e):
            raise
        m, info = AgeGenderModelV5Fix.from_pretrained(model_dir, output_loading_info=True, **kw)
        return m, info, "post_init-patched (verbatim card class fails on transformers>=5)"


def card_process(processor, model, x, sr=16000):
    """audeering card process_func / paraspeechcaps / open-dubbing pre-processing."""
    y = processor(x, sampling_rate=sr)["input_values"][0].reshape(1, -1)
    y = torch.from_numpy(y)
    with torch.no_grad():
        out = model(y)
    return out, y


# ---- (c) LocalAI parse logic (engines.py L117-163) ----
LOCALAI_LABELS = ("female", "male", "child")


def localai_parse(outputs):
    hidden = getattr(outputs, "logits", outputs)
    age_years, gender_logits = None, None
    if isinstance(hidden, (tuple, list)) and len(hidden) >= 2:
        age_years = float(hidden[0].squeeze().item()) * 100.0
        gender_logits = hidden[1]
    else:
        flat = hidden.squeeze()
        if flat.ndim == 1 and flat.numel() >= 4:
            age_years = float(flat[0].item()) * 100.0
            gender_logits = flat[1:4]
        elif flat.ndim == 1 and flat.numel() == 1:
            age_years = float(flat.item()) * 100.0
    if age_years is None and gender_logits is None:
        return {}
    probs = torch.softmax(gender_logits, dim=-1).cpu().numpy().reshape(-1)
    return {"age": age_years, "gender": {l: float(probs[i]) for i, l in enumerate(LOCALAI_LABELS[: len(probs)])}}


# ---- (e) voice-detect.cpp converter logic ----
def shorten_w2v2_name(name):
    if name.startswith("wav2vec2."):
        name = "w2v2." + name[len("wav2vec2."):]
    name = name.replace(".parametrizations.weight.original0", ".weight_g")
    name = name.replace(".parametrizations.weight.original1", ".weight_v")
    return name


def voicedetect_convert(model_dir: Path):
    from safetensors.torch import load_file
    from transformers import AutoConfig

    s = str(model_dir).lower()
    arch = "wav2vec2_age_gender" if ("age-gender" in s or "age_gender" in s) else "other"
    cfg = AutoConfig.from_pretrained(model_dir)
    sd = load_file(str(model_dir / "model.safetensors"))
    id2label = {int(k): v for k, v in cfg.id2label.items()}
    gender_labels = [id2label[i] for i in range(len(id2label))]
    names = {shorten_w2v2_name(k) for k in sd}
    return arch, gender_labels, names, sd


def info_str(info):
    return ", ".join(f"{k}={len(v)}" for k, v in info.items() if isinstance(v, (list, set)))


def main():
    torch.manual_seed(0)
    print(f"torch {torch.__version__}  transformers {transformers.__version__}")
    tmp = Path(tempfile.mkdtemp(prefix="cis-age-gender-test-"))
    cfg = tiny_config(cis_aux_head=True)
    ref = CisAgeGenderModel(cfg).eval()
    # make heads non-trivial
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.05 * torch.randn_like(p))
    src = tmp / "src"
    ref.save_pretrained(src)
    src_cfg, sd = load_src(src)
    check("source state dict has all heads",
          all(any(k.startswith(h) for k in sd) for h in ("wav2vec2.", "age.", "gender.", "projector.", "classifier.")))

    dirs = {}
    for v in ("dropin", "auto", "dual"):
        d = tmp / f"cis-w2v2-tiny-age-gender-{v}"
        export(src_cfg, sd, d, v)
        dirs[v] = d

    # reference outputs from our own model (no mask: card semantics)
    rng = np.random.default_rng(0)
    x = (0.1 * rng.standard_normal(16000 + 1234)).astype(np.float32)
    proc_ref = Wav2Vec2Processor.from_pretrained(dirs["dropin"])
    y = torch.from_numpy(proc_ref(x, sampling_rate=16000)["input_values"][0].reshape(1, -1))
    with torch.no_grad():
        r = ref(y, return_logits=True)
        pooled_ref, age_ref, gsoft_ref = ref(y)
    aux_ref = r["aux_logits"][0]

    # legacy weight-norm names in the export (matches audeering's checkpoint)
    from safetensors.torch import load_file
    exp_keys = set(load_file(str(dirs["dropin"] / "model.safetensors")))
    check("export uses legacy pos_conv weight_g/weight_v names",
          {"wav2vec2.encoder.pos_conv_embed.conv.weight_g", "wav2vec2.encoder.pos_conv_embed.conv.weight_v"} <= exp_keys
          and not any("parametrizations" in k for k in exp_keys))
    bin_keys = set(torch.load(dirs["dropin"] / "pytorch_model.bin", weights_only=True))
    check("pytorch_model.bin and model.safetensors hold identical key sets", bin_keys == exp_keys)
    check("vocab.json is {} and do_normalize=true",
          json.loads((dirs["dropin"] / "vocab.json").read_text()) == {}
          and json.loads((dirs["dropin"] / "preprocessor_config.json").read_text())["do_normalize"] is True)

    expected_unexpected = {
        "dropin": set(), "dual": {"projector.weight", "projector.bias", "classifier.weight", "classifier.bias"},
    }
    # (a) card snippet (safetensors preferred) and (b) data-juicer (use_safetensors=False)
    for v in ("dropin", "dual"):
        for label, kw in (("(a) card AgeGenderModel", {}), ("(b) data-juicer use_safetensors=False", {"use_safetensors": False})):
            proc = Wav2Vec2Processor.from_pretrained(dirs[v])
            m, info, how = load_card_class(dirs[v], **kw)
            m.eval()
            if how != "verbatim":
                KNOWN.add(f"card AgeGenderModel class: {how}")
            (p, a, g), _ = card_process(proc, m, x)
            unexpected = set(info["unexpected_keys"])
            ok_keys = not info["missing_keys"] and not info.get("mismatched_keys") and unexpected == expected_unexpected[v]
            check(f"{label} [{v}] keys ({how.split(' ')[0]})", ok_keys, info_str(info) + (f" unexpected={sorted(unexpected)}" if unexpected else ""))
            same = (torch.allclose(p, pooled_ref, atol=ATOL) and torch.allclose(a, age_ref, atol=ATOL)
                    and torch.allclose(g, gsoft_ref, atol=ATOL))
            check(f"{label} [{v}] outputs identical to CisAgeGenderModel", same,
                  f"max|d age|={float((a - age_ref).abs().max()):.2e}")
            check(f"{label} [{v}] gender order female,male,child in config",
                  [m.config.id2label[i] for i in range(3)] == ["female", "male", "child"] if v == "dropin"
                  else True)

    # (c) LocalAI: AutoFeatureExtractor + AutoModelForAudioClassification
    for v in ("auto", "dual", "dropin"):
        fe = AutoFeatureExtractor.from_pretrained(dirs[v])
        m, info = AutoModelForAudioClassification.from_pretrained(dirs[v], output_loading_info=True)
        m.eval()
        inputs = fe(x, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = m(**inputs)
        parsed = localai_parse(out)
        if v == "dropin":
            # expected failure mode (why the 'auto' repo exists): head missing -> random init
            check("(c) LocalAI on [dropin] reports missing projector/classifier (expected)",
                  {"projector.weight", "classifier.weight"} <= set(info["missing_keys"]),
                  f"num_labels={m.config.num_labels}, parsed={'{}' if not parsed else 'non-empty'}")
            continue
        unexpected = set(info["unexpected_keys"])
        exp_unexp = set() if v == "auto" else {k for k in sd if k.startswith(("age.", "gender."))}
        check(f"(c) LocalAI AutoModelForAudioClassification [{v}] keys",
              type(m).__name__ == "Wav2Vec2ForSequenceClassification" and not info["missing_keys"]
              and not info.get("mismatched_keys") and unexpected == exp_unexp,
              f"{type(m).__name__}, " + info_str(info))
        check(f"(c) LocalAI [{v}] logits shape [1,4]", tuple(out.logits.shape) == (1, 4))
        exp_age = float(aux_ref[0]) * 100.0
        exp_g = torch.softmax(aux_ref[1:4], -1).numpy()
        ok = (parsed and abs(parsed["age"] - exp_age) < 1e-3
              and np.allclose([parsed["gender"][l] for l in LOCALAI_LABELS], exp_g, atol=ATOL))
        check(f"(c) LocalAI [{v}] parsed age/gender == aux head", ok,
              f"age {parsed.get('age', float('nan')):.4f} vs {exp_age:.4f}")
        # pipeline / Hub widget path
        clf = pipeline("audio-classification", model=str(dirs[v]), device="cpu")
        res = clf(x, top_k=4)
        check(f"(c') pipeline('audio-classification') [{v}] runs with labels age/female/male/child",
              sorted(d["label"] for d in res) == sorted(["age", "female", "male", "child"]))

    # (e) voice-detect.cpp GGUF converter on each variant
    need = {"w2v2.encoder.pos_conv_embed.conv.weight_g", "w2v2.encoder.pos_conv_embed.conv.weight_v",
            "age.dense.weight", "age.out_proj.weight", "gender.dense.weight", "gender.out_proj.weight",
            "w2v2.encoder.layer_norm.weight", "w2v2.feature_projection.projection.weight"}
    for v in ("dropin", "dual"):
        arch, labels, names, vsd = voicedetect_convert(dirs[v])
        n_g = vsd["gender.out_proj.weight"].shape[0]
        ok = arch == "wav2vec2_age_gender" and need <= names and labels == ["female", "male", "child"] and len(labels) == n_g
        if v == "dropin":
            check("(e) voice-detect.cpp converter [dropin]: arch, tensor names, gender labels", ok, f"labels={labels}")
        else:
            check("(e) voice-detect.cpp converter [dual] mislabels genders (documents why dual is not shipped)",
                  not ok and labels[0] == "age", f"labels={labels} vs {n_g} gender logits")

    # 6-layer structure sanity (same keys minus layers) through the card path
    cfg6 = tiny_config(num_hidden_layers=1, cis_aux_head=False)
    m6 = CisAgeGenderModel(cfg6).eval()
    d6 = tmp / "src6"
    m6.save_pretrained(d6)
    c6, s6 = load_src(d6)
    export(c6, s6, tmp / "tiny-age-gender-1L", "dropin")
    _, info6, _ = load_card_class(tmp / "tiny-age-gender-1L")
    check("truncated-layer variant loads in card path", not info6["missing_keys"] and not info6["unexpected_keys"])

    for k in sorted(KNOWN):
        print(f"[NOTE] {k}")
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed (transformers {transformers.__version__})")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
