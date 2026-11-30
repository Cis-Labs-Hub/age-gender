"""Write a Hugging Face repo layout from trained CisAgeGenderModel weights.

Variants (see README "Dual-head design"):

  dropin  audeering-identical: wav2vec2.* + age.* + gender.*, id2label {female,male,child}.
          For the card's AgeGenderModel snippet, data-juicer, open-dubbing, paraspeechcaps,
          SpeechCraft, LAION clap2, and localai-org/voice-detect.cpp's GGUF converter.
  auto    stock Wav2Vec2ForSequenceClassification: wav2vec2.* + projector.* + classifier.*,
          id2label {age,female,male,child}. For AutoModelForAudioClassification consumers
          (LocalAI speaker-recognition backend, pipeline("audio-classification")).
  dual    both heads + 4-label id2label in one repo. Loads in both paths, but each path logs
          the other head as unexpected keys, and voice-detect.cpp takes its gender labels
          from id2label (would mislabel). Kept for testing; not the recommended release.

Files written: config.json, preprocessor_config.json (do_normalize=true), vocab.json ({}),
model.safetensors and pytorch_model.bin (data-juicer loads with use_safetensors=False).
Positional-conv weight norm is written with the legacy names weight_g / weight_v, exactly
like audeering's checkpoint, so old and new transformers versions both remap it.

Usage:
  python export_layout.py --src runs/24L/final --out export/24L-dropin --variant dropin
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file

PREPROCESSOR_CONFIG = {
    "do_normalize": True,
    "feature_extractor_type": "Wav2Vec2FeatureExtractor",
    "feature_size": 1,
    "padding_side": "right",
    "padding_value": 0.0,
    "return_attention_mask": True,
    "sampling_rate": 16000,
}

GENDER_ID2LABEL = {"0": "female", "1": "male", "2": "child"}
AUX_ID2LABEL = {"0": "age", "1": "female", "2": "male", "3": "child"}

# keys we never publish (training-only config fields)
_DROP_CONFIG_KEYS = {"_name_or_path", "cis_aux_head", "transformers_version", "torch_dtype", "dtype",
                     "architectures", "id2label", "label2id", "num_labels", "problem_type",
                     "finetuning_task", "gradient_checkpointing", "_attn_implementation_autoset"}


def legacy_weight_norm_names(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        k = k.replace(".parametrizations.weight.original0", ".weight_g")
        k = k.replace(".parametrizations.weight.original1", ".weight_v")
        out[k] = v
    return out


def select_keys(sd: dict, variant: str) -> dict:
    heads = {"dropin": ("age.", "gender."), "auto": ("projector.", "classifier."),
             "dual": ("age.", "gender.", "projector.", "classifier.")}[variant]
    keep = {k: v for k, v in sd.items() if k.startswith("wav2vec2.") or k.startswith(heads)}
    missing = [h for h in heads if not any(k.startswith(h) for k in keep)]
    if missing:
        raise SystemExit(f"source weights lack heads {missing} needed for variant {variant}")
    return keep


def build_config(src_cfg: dict, variant: str, extra: dict | None = None) -> dict:
    cfg = {k: v for k, v in src_cfg.items() if k not in _DROP_CONFIG_KEYS}
    if variant == "dropin":
        cfg["architectures"] = ["AgeGenderModel"]
        cfg["id2label"], cfg["label2id"] = GENDER_ID2LABEL, {v: int(k) for k, v in GENDER_ID2LABEL.items()}
    else:
        cfg["architectures"] = ["Wav2Vec2ForSequenceClassification"]
        cfg["id2label"], cfg["label2id"] = AUX_ID2LABEL, {v: int(k) for k, v in AUX_ID2LABEL.items()}
    cfg["model_type"] = "wav2vec2"
    cfg["finetuning_task"] = "age-gender"
    cfg["use_weighted_layer_sum"] = False
    cfg["torch_dtype"] = "float32"
    cfg["transformers_version"] = transformers.__version__
    cfg["classifier_proj_size"] = cfg.get("classifier_proj_size", 256)
    cfg.update(extra or {})
    return dict(sorted(cfg.items()))


def load_src(src: Path):
    cfg = json.loads((src / "config.json").read_text())
    if (src / "model.safetensors").exists():
        sd = load_file(str(src / "model.safetensors"))
    else:
        sd = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)
    return cfg, sd


def export(src_cfg: dict, sd: dict, out: Path, variant: str, extra_cfg: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sd = legacy_weight_norm_names(select_keys(sd, variant))
    sd = {k: v.detach().to(torch.float32).contiguous().clone() for k, v in sorted(sd.items())}
    if variant in ("auto", "dual"):
        assert sd["classifier.weight"].shape[0] == 4, "aux classifier must have 4 outputs"
    if variant in ("dropin", "dual"):
        assert sd["age.out_proj.weight"].shape[0] == 1 and sd["gender.out_proj.weight"].shape[0] == 3
    cfg = build_config(src_cfg, variant, extra_cfg)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR_CONFIG, indent=2) + "\n")
    (out / "vocab.json").write_text("{}\n")
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    torch.save(sd, out / "pytorch_model.bin")
    return {"variant": variant, "n_tensors": len(sd), "n_params": sum(v.numel() for v in sd.values()),
            "layers": cfg.get("num_hidden_layers"), "out": str(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="dir with config.json + model.safetensors")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--variant", choices=["dropin", "auto", "dual"], default="dropin")
    args = ap.parse_args()
    cfg, sd = load_src(args.src)
    print(json.dumps(export(cfg, sd, args.out, args.variant), indent=2))
    print("files:", sorted(os.listdir(args.out)))


if __name__ == "__main__":
    main()
