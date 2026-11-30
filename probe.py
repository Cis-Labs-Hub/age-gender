"""5-minute L4 probe: stack check + training throughput for the age/gender recipe.

  colab run --gpu L4 --timeout 0 experiments/2026-11-30-age-gender/probe.py

Reports: python/torch/CUDA/transformers versions, nvidia-smi, soundfile/libsndfile (mp3 for
Common Voice), ffmpeg, that facebook/wav2vec2-large-robust (pytorch_model.bin only) loads into
CisAgeGenderModel with all backbone keys, then clips/s and peak memory for train steps
(bf16 autocast, gradient checkpointing, frozen CNN, Adam) over 24L/6L x bs 16/32 x 4/6 s clips,
plus fp32 batch-size-1 inference clips/s (what eval.py and consumers do). Stops early at --budget-s.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import CisAgeGenderModel, config_from_base  # noqa: E402

SR = 16000


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def train_steps(model, bs, secs, steps, warmup, device):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    x = torch.randn(bs, int(secs * SR), device=device)
    mask = torch.ones_like(x, dtype=torch.long)
    age = torch.rand(bs, device=device)
    g = torch.randint(0, 3, (bs,), device=device)
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + steps):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, attention_mask=mask, return_logits=True)
        loss = ((out["age"].float() - age) ** 2).mean() + torch.nn.functional.cross_entropy(out["gender_logits"].float(), g)
        loss = loss + torch.nn.functional.cross_entropy(out["aux_logits"][:, 1:4].float(), g)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    return {"clips_per_s": bs * steps / dt, "step_s": dt / steps, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-s", type=float, default=270)
    ap.add_argument("--steps", type=int, default=6)
    args = ap.parse_args()
    T0 = time.time()
    import transformers

    rep = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "nvidia_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
           "ffmpeg": bool(shutil.which("ffmpeg")), "cpu_count": sh("nproc"), "disk_free": sh("df -h /content | tail -1")}
    try:
        import soundfile as sf

        rep["libsndfile"] = sf.__libsndfile_version__
        rep["sf_mp3"] = "MP3" in sf.available_formats()
    except Exception as e:  # noqa: BLE001
        rep["soundfile"] = f"ERR {e}"
    for mod in ("datasets", "pyarrow", "scipy", "safetensors"):
        try:
            rep[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            rep[mod] = f"ERR {e}"
    print(json.dumps(rep, indent=2), flush=True)
    assert torch.cuda.is_available(), "no GPU"
    dev = torch.device("cuda")

    t = time.time()
    cfg = config_from_base(num_hidden_layers=24)
    model, info = CisAgeGenderModel.from_pretrained("facebook/wav2vec2-large-robust", config=cfg, output_loading_info=True)
    miss = [k for k in info["missing_keys"] if not k.startswith(("age.", "gender.", "projector.", "classifier."))]
    print(json.dumps({"base_load_s": round(time.time() - t, 1), "backbone_missing": miss,
                      "n_unexpected": len(info["unexpected_keys"]), "n_params_M": sum(p.numel() for p in model.parameters()) / 1e6}), flush=True)
    assert not miss

    results = []
    for layers in (24, 6):
        if layers == 6:
            cfg6 = config_from_base(num_hidden_layers=6)
            model = CisAgeGenderModel.from_pretrained("facebook/wav2vec2-large-robust", config=cfg6)
        model.freeze_feature_encoder()
        model.gradient_checkpointing_enable()
        model.to(dev).train()
        for bs in (16, 32):
            for secs in (4.0, 6.0):
                if time.time() - T0 > args.budget_s:
                    print("budget reached; stopping", flush=True)
                    break
                try:
                    r = train_steps(model, bs, secs, args.steps, 2, dev)
                except torch.cuda.OutOfMemoryError:
                    r = {"oom": True}
                    torch.cuda.empty_cache()
                r.update(layers=layers, bs=bs, secs=secs)
                results.append(r)
                print(json.dumps(r), flush=True)
        # fp32 bs=1 inference (eval / consumer path), 5 s clips
        model.eval()
        x = torch.randn(1, 5 * SR, device=dev)
        with torch.no_grad():
            for _ in range(3):
                model(x)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(20):
                model(x)
            torch.cuda.synchronize()
        inf = {"layers": layers, "infer_fp32_bs1_5s_clips_per_s": 20 / (time.time() - t)}
        results.append(inf)
        print(json.dumps(inf), flush=True)
        del model
        torch.cuda.empty_cache()
    print("PROBE_RESULT " + json.dumps({"env": rep, "results": results, "elapsed_s": time.time() - T0}), flush=True)


if __name__ == "__main__":
    main()
