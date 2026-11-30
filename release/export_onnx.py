"""Export an `auto` repo dir (export_layout.py --variant auto) to ONNX in the transformers.js / optimum layout.

Writes into OUT/:
  onnx/model.onnx              fp32 (TorchScript exporter, opset 17, dynamic batch and length)
  onnx/model_quantized.onnx    dynamic int8, MatMul only, per-channel (the transformers.js "q8" file)
  config.json, preprocessor_config.json   copied from the auto dir (lets the Space load OUT as a local model)
  parity.json                  PyTorch vs ONNX Runtime on random clips
Input `input_values` [batch, samples] float32 = 16 kHz audio normalized to zero mean / unit variance (what
Wav2Vec2FeatureExtractor(do_normalize=True) produces); output `logits` [batch, 4] = [age, female, male, child].
No attention mask, mean pooling over all frames: identical to the consumers' batch-size-1 call.
Conv layers (feature encoder, positional convolution) stay fp32 in the int8 file, as for the forced aligner
(ConvInteger has no int8-weight kernel in ONNX Runtime).

Usage: python export_onnx.py AUTO_DIR OUT [--n 4] [--lengths 1.0,3.7,10]
Tested on CPU with torch 2.15.0, transformers 5.24.1, onnx 1.23.2, onnxruntime 1.32.0.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification


class LogitsOnly(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_values):
        return self.m(input_values=input_values).logits


def age_probs(logits: np.ndarray):
    z = logits[..., 1:4] - logits[..., 1:4].max(-1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    return logits[..., 0] * 100.0, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("auto_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--lengths", default="1.0,3.7,10.0", help="seconds; one random clip per length and seed")
    ap.add_argument("--n", type=int, default=2, help="random seeds per length")
    ap.add_argument("--skip-fp32", action="store_true", help="reuse an existing onnx/model.onnx")
    a = ap.parse_args()

    cfg = json.loads((a.auto_dir / "config.json").read_text())
    if cfg.get("architectures") != ["Wav2Vec2ForSequenceClassification"] or len(cfg.get("id2label", {})) != 4:
        raise SystemExit(f"{a.auto_dir} is not an 'auto' export (needs Wav2Vec2ForSequenceClassification, 4 labels)")
    onnx_dir = a.out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "preprocessor_config.json"):
        shutil.copy(a.auto_dir / f, a.out / f)

    model = Wav2Vec2ForSequenceClassification.from_pretrained(a.auto_dir, dtype=torch.float32,
                                                              attn_implementation="eager").eval()
    fe = AutoFeatureExtractor.from_pretrained(a.auto_dir)
    fp32, q8 = onnx_dir / "model.onnx", onnx_dir / "model_quantized.onnx"
    if not a.skip_fp32:
        x = torch.from_numpy(np.random.default_rng(0).standard_normal(16000 * 2).astype(np.float32))[None]
        with torch.inference_mode():
            torch.onnx.export(LogitsOnly(model), (x,), str(fp32), input_names=["input_values"], output_names=["logits"],
                              dynamic_axes={"input_values": {0: "batch_size", 1: "sequence_length"},
                                            "logits": {0: "batch_size"}},
                              opset_version=17, dynamo=False, do_constant_folding=True)
        onnx.checker.check_model(str(fp32))
    # Reference from a freshly loaded model: the TorchScript export leaves the traced module altered (on a tiny
    # random model, the post-export PyTorch outputs differed from both a fresh load and the ONNX file by ~4e-3).
    model = Wav2Vec2ForSequenceClassification.from_pretrained(a.auto_dir, dtype=torch.float32,
                                                              attn_implementation="eager").eval()
    quantize_dynamic(str(fp32), str(q8), weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])

    sess = {k: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for k, p in (("fp32", fp32), ("int8", q8))}
    lengths = [float(s) for s in a.lengths.split(",") if s]
    res = {k: {"max_logit_diff": 0.0, "max_age_years_diff": 0.0, "max_prob_diff": 0.0, "argmax_agree": 0} for k in sess}
    n = 0
    for L in lengths:
        for seed in range(a.n):
            rng = np.random.default_rng(1000 + seed)
            t = np.arange(int(L * 16000)) / 16000
            wav = (0.3 * np.sin(2 * np.pi * rng.uniform(90, 300) * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
                   + 0.05 * rng.standard_normal(len(t))).astype(np.float32)
            iv = fe(wav, sampling_rate=16000, return_tensors="np")["input_values"].astype(np.float32)
            with torch.no_grad():
                ref = model(input_values=torch.from_numpy(iv)).logits.numpy()
            ra, rp = age_probs(ref)
            for k, s in sess.items():
                got = s.run(["logits"], {"input_values": iv})[0]
                ga, gp = age_probs(got)
                r = res[k]
                r["max_logit_diff"] = max(r["max_logit_diff"], float(np.abs(got - ref).max()))
                r["max_age_years_diff"] = max(r["max_age_years_diff"], float(np.abs(ga - ra).max()))
                r["max_prob_diff"] = max(r["max_prob_diff"], float(np.abs(gp - rp).max()))
                r["argmax_agree"] += int(gp.argmax(-1)[0] == rp.argmax(-1)[0])
            n += 1
    sizes = {f.name: f.stat().st_size for f in sorted(onnx_dir.glob("*.onnx"))}
    parity = {"n_inputs": n, "lengths_s": lengths, "fp32": res["fp32"], "int8": res["int8"], "file_bytes": sizes,
              "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                           "transformers": __import__("transformers").__version__},
              "source": str(a.auto_dir), "num_hidden_layers": cfg.get("num_hidden_layers")}
    (a.out / "parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    for k, v in sizes.items():
        print(f"{k:28s} {v / 1e6:9.1f} MB")
    print(json.dumps({k: parity[k] for k in ("fp32", "int8")}, indent=2))
    if res["fp32"]["max_logit_diff"] > 1e-3:  # int8 is reported, not gated: judge it on real eval clips
        raise SystemExit(f"fp32 parity failed: max logit diff {res['fp32']['max_logit_diff']:.2e} > 1e-3")


if __name__ == "__main__":
    main()
