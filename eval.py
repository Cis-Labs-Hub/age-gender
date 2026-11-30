"""Head-to-head eval on held-out speakers (prep_data.py test split), per source and per gender.

Models (each run clip-by-clip at batch size 1, exactly like the consumers: feature extractor
with do_normalize, no attention mask, full stored clip up to 10 s):
  ours       an exported *dropin* dir (export_layout.py), via the card-style class
  ours-auto  optional exported *auto* dir via AutoModelForAudioClassification, parsed like LocalAI
  audeering  OFF by default (--with-audeering). audeering's weights are CC-BY-NC-SA-4.0; we run them
             for evaluation only and never redistribute them or their outputs.

  python eval.py --data /content/data --ours /content/export/24L-dropin --ours-auto /content/export/24L-auto \
      --out /content/eval/24L [--with-audeering --audeering-id audeering/wav2vec2-large-robust-24-ft-age-gender]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import ShardDataset, fmt, summarize  # noqa: E402

GENDER_NAMES = {0: "female", 1: "male", 2: "child", -1: "unknown"}


def card_class():
    """audeering card AgeGenderModel (layout), with post_init so it loads on transformers 4.x and 5.x."""
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class ModelHead(nn.Module):
        def __init__(self, config, num_labels):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class AgeGenderModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.age = ModelHead(config, 1)
            self.gender = ModelHead(config, 3)
            self.post_init()

        def forward(self, input_values):
            h = torch.mean(self.wav2vec2(input_values)[0], dim=1)
            return h, self.age(h), torch.softmax(self.gender(h), dim=1)

    return AgeGenderModel


class CardRunner:
    def __init__(self, path, device, dtype):
        from transformers import Wav2Vec2FeatureExtractor

        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(path)
        self.model, info = card_class().from_pretrained(path, output_loading_info=True)
        bad = [k for k in info["missing_keys"]]
        assert not bad, f"{path}: missing keys {bad[:5]}"
        self.model.to(device, dtype=dtype).eval()
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def __call__(self, x):
        y = torch.from_numpy(self.fe(x, sampling_rate=16000)["input_values"][0].reshape(1, -1))
        _, age, g = self.model(y.to(self.device, dtype=self.dtype))
        return float(age.float().squeeze()) * 100.0, g.float().squeeze(0).cpu().numpy()


class AutoRunner:
    """LocalAI's path: AutoFeatureExtractor + AutoModelForAudioClassification, logits [age, f, m, c]."""

    def __init__(self, path, device, dtype):
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.fe = AutoFeatureExtractor.from_pretrained(path)
        self.model, info = AutoModelForAudioClassification.from_pretrained(path, output_loading_info=True)
        assert not info["missing_keys"], f"{path}: missing keys {info['missing_keys'][:5]}"
        self.model.to(device, dtype=dtype).eval()
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def __call__(self, x):
        inp = self.fe(x, sampling_rate=16000, return_tensors="pt")
        inp = {k: (v.to(self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device)) for k, v in inp.items()}
        flat = self.model(**inp).logits.float().squeeze()
        return float(flat[0]) * 100.0, torch.softmax(flat[1:4], -1).cpu().numpy()


def run(name, runner, ds, limit_per_source=None):
    preds, t0 = [], time.time()
    seen = {}
    for i, r in enumerate(ds.rows):
        if limit_per_source and seen.get(r["source"], 0) >= limit_per_source:
            continue
        seen[r["source"]] = seen.get(r["source"], 0) + 1
        age, g = runner(ds.audio(i))
        preds.append({"i": i, "age": age, "g": g.tolist()})
        if len(preds) % 500 == 0:
            print(f"  {name}: {len(preds)} clips, {len(preds) / (time.time() - t0):.1f} clips/s", flush=True)
    return preds


def tables(results: dict, ds) -> tuple[dict, str]:
    rows = ds.rows
    out, md = {}, []
    groups = {"all": lambda r: True}
    for s in sorted({r["source"] for r in rows}):
        groups[f"source={s}"] = (lambda s: lambda r: r["source"] == s)(s)
    for g in (0, 1, 2, -1):
        groups[f"gender={GENDER_NAMES[g]}"] = (lambda g: lambda r: r["gender"] == g)(g)
    cols = ["n", "age_mae", "decade_acc", "gender_uar", "child_recall", "adult_fm_acc"]
    for gname, fn in groups.items():
        sec = {}
        for mname, preds in results.items():
            sel = [p for p in preds if fn(rows[p["i"]])]
            if not sel:
                continue
            rr = [rows[p["i"]] for p in sel]
            sec[mname] = summarize([p["age"] for p in sel], [r["age_years"] if r["age_mask"] else 0.0 for r in rr],
                                   [bool(r["age_mask"]) for r in rr], [r["age_decade"] for r in rr],
                                   [p["g"] for p in sel], [r["gender"] for r in rr])
        if not sec:
            continue
        out[gname] = sec
        md += [f"\n### {gname}\n", "| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for mname, m in sec.items():
            md.append(f"| {mname} | " + " | ".join(fmt(m.get(c)) for c in cols) + " |")
    return out, "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ours", type=Path, help="exported dropin dir (export_layout.py output)")
    ap.add_argument("--ours-auto", type=Path, help="exported auto dir (LocalAI path)")
    ap.add_argument("--with-audeering", action="store_true",
                    help="ALSO run audeering's CC-BY-NC-SA weights (evaluation only; nothing redistributed)")
    ap.add_argument("--audeering-id", default="audeering/wav2vec2-large-robust-24-ft-age-gender",
                    help="comma-separated; each becomes runner 'audeering-<N>L' (N from the repo id)")
    ap.add_argument("--sources", default="")
    ap.add_argument("--limit-per-source", type=int, default=0)
    ap.add_argument("--fp16", action="store_true", help="half precision (default fp32, like consumers)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if (args.fp16 and device.type == "cuda") else torch.float32
    ds = ShardDataset(args.data, args.split, [s for s in args.sources.split(",") if s] or None)
    print(f"{args.split}: {len(ds)} clips, {len({r['speaker'] for r in ds.rows})} speakers", flush=True)
    runners = {}
    if args.ours:
        runners["ours"] = lambda: CardRunner(args.ours, device, dtype)
    if args.ours_auto:
        runners["ours-auto"] = lambda: AutoRunner(args.ours_auto, device, dtype)
    if args.with_audeering:
        print("NOTE: running audeering CC-BY-NC-SA-4.0 weights for evaluation only.", flush=True)
        for aid in [a for a in args.audeering_id.split(",") if a]:
            tag = "audeering-" + ("6L" if "-6-" in aid else "24L" if "-24-" in aid else aid.split("/")[-1])
            runners[tag] = (lambda a=aid: CardRunner(a, device, dtype))
    if not runners:
        raise SystemExit("nothing to evaluate: pass --ours and/or --ours-auto")

    results = {}
    for name, make in runners.items():
        r = make()
        results[name] = run(name, r, ds, args.limit_per_source or None)
        del r
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary, md = tables(results, ds)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"split": args.split, "models": {k: str(v) for k, v in
                                            {"ours": args.ours, "ours-auto": args.ours_auto,
                                             "audeering": args.audeering_id if args.with_audeering else None}.items()},
            "n_clips": len(ds), "dtype": str(dtype)}
    (args.out / "eval_summary.json").write_text(json.dumps({"meta": meta, "tables": summary}, indent=2))
    (args.out / "eval_tables.md").write_text(md + "\n")
    import pyarrow as pa
    import pyarrow.parquet as pq

    flat = [{"model": m, "id": ds.rows[p["i"]]["id"], "source": ds.rows[p["i"]]["source"],
             "speaker": ds.rows[p["i"]]["speaker"], "age_pred": p["age"], "p_female": p["g"][0], "p_male": p["g"][1],
             "p_child": p["g"][2], "age_true": ds.rows[p["i"]]["age_years"], "gender_true": ds.rows[p["i"]]["gender"]}
            for m, preds in results.items() for p in preds]
    pq.write_table(pa.Table.from_pylist(flat), args.out / "predictions.parquet")
    print(md)


if __name__ == "__main__":
    main()
