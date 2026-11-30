"""Fine-tune wav2vec2-large-robust into an audeering-layout age/gender model (Colab, L4).

Recipe follows audeering's paper (arXiv 2306.16962): Adam lr 1e-4, 5 epochs, CCC loss on age
(target = years/100) + cross-entropy on 3-way gender (female, male, child). Additions:
age loss masked where age is unknown; gender CE ignores unknown (-1); a jointly trained linear
aux head (projector/classifier, 4 logits [age, f, m, c]) for AutoModelForAudioClassification
consumers; optional inverse-frequency sampling over decade x gender cells.

  # 2-minute smoke test on the GPU
  python train.py --data /content/data --out /content/runs/smoke --layers 24 --limit 512 --max-steps 30
  # 24-layer run (resumes automatically from --out/ckpt-last.pt)
  python train.py --data /content/data --out /content/runs/24L --layers 24 --epochs 5
  # 6-layer variant (first 6 transformer layers of the base)
  python train.py --data /content/data --out /content/runs/6L --layers 6 --epochs 5
  # CPU unit smoke with a tiny random model (no downloads)
  python train.py --data /tmp/agtest --out /tmp/agrun --tiny --max-steps 4 --batch-size 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import ShardDataset, summarize  # noqa: E402
from model import CisAgeGenderModel, config_from_base, tiny_config  # noqa: E402

SR = 16000


def ccc_loss(pred, target):
    """1 - concordance correlation coefficient (batch-level)."""
    if pred.numel() < 2:
        return F.mse_loss(pred, target)
    pm, tm = pred.mean(), target.mean()
    pv, tv = pred.var(unbiased=False), target.var(unbiased=False)
    cov = ((pred - pm) * (target - tm)).mean()
    return 1.0 - 2.0 * cov / (pv + tv + (pm - tm) ** 2 + 1e-8)


class Collate:
    def __init__(self, ds: ShardDataset, train: bool, max_seconds: float, seed: int):
        self.ds, self.train, self.max_len = ds, train, int(max_seconds * SR)
        self.rng = np.random.default_rng(seed)

    def __call__(self, idx):
        xs, rows = [], []
        for i in idx:
            x = self.ds.audio(i)
            if len(x) > self.max_len:
                s = int(self.rng.integers(0, len(x) - self.max_len + 1)) if self.train else (len(x) - self.max_len) // 2
                x = x[s: s + self.max_len]
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)  # == Wav2Vec2FeatureExtractor(do_normalize=True)
            xs.append(x)
            rows.append(self.ds.rows[i])
        L = max(len(x) for x in xs)
        wav = torch.zeros(len(xs), L)
        mask = torch.zeros(len(xs), L, dtype=torch.long)
        for j, x in enumerate(xs):
            wav[j, : len(x)] = torch.from_numpy(x)
            mask[j, : len(x)] = 1
        age = torch.tensor([0.0 if not r["age_mask"] else r["age_years"] for r in rows]) / 100.0
        return {
            "input_values": wav, "attention_mask": mask, "age": age,
            "age_mask": torch.tensor([bool(r["age_mask"]) for r in rows]),
            "gender": torch.tensor([int(r["gender"]) for r in rows]),
            "decade": torch.tensor([int(r["age_decade"]) for r in rows]),
            "source": [r["source"] for r in rows],
        }


def epoch_order(ds: ShardDataset, epoch: int, seed: int, balance_power: float) -> list[int]:
    """Deterministic per-epoch sample order (so a resumed run continues identically)."""
    rng = np.random.default_rng(seed * 1000 + epoch)
    n = len(ds)
    if balance_power <= 0:
        return rng.permutation(n).tolist()
    cells = [(r["age_decade"], r["gender"]) for r in ds.rows]
    cnt = Counter(cells)
    w = np.array([cnt[c] ** (-balance_power) for c in cells], dtype=np.float64)
    return rng.choice(n, size=n, replace=True, p=w / w.sum()).tolist()


def losses(out, batch, args):
    am, g = batch["age_mask"], batch["gender"]
    zero = out["age"].sum() * 0.0
    age_l = (ccc_loss if args.age_loss == "ccc" else F.mse_loss)(out["age"][am].float(), batch["age"][am]) if am.any() else zero
    gen_l = F.cross_entropy(out["gender_logits"].float(), g, ignore_index=-1) if (g >= 0).any() else zero
    total = args.age_weight * age_l + gen_l
    logs = {"age_loss": float(age_l.detach()), "gender_loss": float(gen_l.detach())}
    if "aux_logits" in out and args.aux_weight > 0:
        aux = out["aux_logits"].float()
        a_age = (ccc_loss if args.age_loss == "ccc" else F.mse_loss)(aux[:, 0][am], batch["age"][am]) if am.any() else zero
        a_gen = F.cross_entropy(aux[:, 1:4], g, ignore_index=-1) if (g >= 0).any() else zero
        total = total + args.aux_weight * (args.age_weight * a_age + a_gen)
        logs.update(aux_age_loss=float(a_age.detach()), aux_gender_loss=float(a_gen.detach()))
    logs["loss"] = float(total.detach())
    return total, logs


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, args):
    model.eval()
    acc = {k: [] for k in ("age", "aux_age", "gp", "aux_gp", "ta", "am", "dec", "g", "src")}
    tot, nb = 0.0, 0
    for b in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(b["input_values"].to(device), attention_mask=b["attention_mask"].to(device), return_logits=True)
        out = {k: v.float().cpu() for k, v in out.items()}
        l, _ = losses(out, b, args)
        tot, nb = tot + float(l), nb + 1
        acc["age"] += (out["age"] * 100).tolist()
        acc["gp"] += torch.softmax(out["gender_logits"], -1).tolist()
        if "aux_logits" in out:
            acc["aux_age"] += (out["aux_logits"][:, 0] * 100).tolist()
            acc["aux_gp"] += torch.softmax(out["aux_logits"][:, 1:4], -1).tolist()
        acc["ta"] += (b["age"] * 100).tolist()
        acc["am"] += b["age_mask"].tolist()
        acc["dec"] += b["decade"].tolist()
        acc["g"] += b["gender"].tolist()
        acc["src"] += b["source"]
    model.train()
    res = {"val_loss": tot / max(nb, 1), "main": summarize(acc["age"], acc["ta"], acc["am"], acc["dec"], acc["gp"], acc["g"])}
    if acc["aux_age"]:
        res["aux"] = summarize(acc["aux_age"], acc["ta"], acc["am"], acc["dec"], acc["aux_gp"], acc["g"])
    src = np.array(acc["src"])
    res["per_source"] = {}
    for s in sorted(set(acc["src"])):
        m = src == s
        pick = lambda k: [v for v, keep in zip(acc[k], m) if keep]  # noqa: E731
        res["per_source"][s] = summarize(pick("age"), pick("ta"), pick("am"), pick("dec"), pick("gp"), pick("g"))
    return res


def save_ckpt(path: Path, model, opt, sched, state):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "state": state, "rng": {"py": random.getstate(), "np": np.random.get_state(),
                                        "torch": torch.get_rng_state()}}, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", default="facebook/wav2vec2-large-robust")
    ap.add_argument("--layers", type=int, default=24, help="24, or 6 (= first 6 layers of the base)")
    ap.add_argument("--tiny", action="store_true", help="tiny random model (CPU unit smoke, no download)")
    ap.add_argument("--sources", default="", help="comma list to restrict training sources")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only N train / N//4 val clips")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--schedule", choices=["constant", "linear"], default="constant",
                    help="after warmup: constant LR, or linear decay to --final-lr-frac at the last step")
    ap.add_argument("--final-lr-frac", type=float, default=0.05)
    ap.add_argument("--val-limit", type=int, default=0, help="evaluate on a fixed random subset of N val clips (0 = all)")
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--max-seconds", type=float, default=6.0, help="random crop length for training")
    ap.add_argument("--age-loss", choices=["ccc", "mse"], default="ccc")
    ap.add_argument("--age-weight", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.5, help="weight of the linear aux head (0 = off)")
    ap.add_argument("--balance-power", type=float, default=0.5, help="cell sampling weight count^-p (0 = uniform)")
    ap.add_argument("--freeze-cnn", type=int, default=1)
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--bf16", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)  # noqa: E702
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else None
    sources = [s for s in args.sources.split(",") if s] or None

    train_ds = ShardDataset(args.data, "train", sources, args.limit or None)
    val_ds = ShardDataset(args.data, "val", sources, (args.limit // 4) if args.limit else (args.val_limit or None))
    print(f"train {len(train_ds)} clips, val {len(val_ds)} clips", flush=True)

    if args.tiny:
        cfg = tiny_config(num_hidden_layers=min(args.layers, 2), cis_aux_head=args.aux_weight > 0)
        model = CisAgeGenderModel(cfg)
    else:
        cfg = config_from_base(args.base, num_hidden_layers=args.layers, cis_aux_head=args.aux_weight > 0)
        # base is Wav2Vec2ForPreTraining with prefix wav2vec2.*: backbone loads, heads are new,
        # quantizer/project_* are dropped; with layers=6 only encoder.layers.0-5 are kept.
        model, info = CisAgeGenderModel.from_pretrained(args.base, config=cfg, output_loading_info=True)
        missing = [k for k in info["missing_keys"] if not k.startswith(("age.", "gender.", "projector.", "classifier."))]
        assert not missing, f"backbone weights missing: {missing[:5]}"
        print(f"loaded {args.base}: new heads {len(info['missing_keys'])} tensors, dropped {len(info['unexpected_keys'])}")
    if args.freeze_cnn:
        model.freeze_feature_encoder()
    if args.grad_ckpt and device.type == "cuda":
        model.gradient_checkpointing_enable()
    model.to(device).train()

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps or int(steps_per_epoch * args.epochs)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    def lr_lambda(s):
        if args.warmup_steps and s < args.warmup_steps:
            return (s + 1) / args.warmup_steps
        if args.schedule == "linear":
            frac = (s - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
            return max(args.final_lr_frac, 1.0 - (1.0 - args.final_lr_frac) * frac)
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    state = {"step": 0, "epoch": 0, "pos": 0, "best_val": float("inf")}

    ck = args.out / "ckpt-last.pt"
    if ck.exists():
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"]); sched.load_state_dict(blob["sched"])  # noqa: E702
        state = blob["state"]
        random.setstate(blob["rng"]["py"]); np.random.set_state(blob["rng"]["np"])  # noqa: E702
        torch.set_rng_state(blob["rng"]["torch"])
        print(f"resumed from {ck} at step {state['step']} (epoch {state['epoch']}, pos {state['pos']})", flush=True)
    (args.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    val_loader = torch.utils.data.DataLoader(
        list(range(len(val_ds))), batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        collate_fn=Collate(val_ds, False, 10.0, args.seed))
    log = open(args.out / "train_log.jsonl", "a")
    t0, seen, micro = time.time(), 0, 0
    opt.zero_grad(set_to_none=True)
    while state["step"] < total_steps:
        order = epoch_order(train_ds, state["epoch"], args.seed, args.balance_power)
        batches = [order[i: i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        loader = torch.utils.data.DataLoader(
            batches[state["pos"]:], batch_size=None, shuffle=False, num_workers=args.workers,
            collate_fn=Collate(train_ds, True, args.max_seconds, args.seed * 7919 + state["epoch"] * 31 + state["pos"]))
        for b in loader:
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(b["input_values"].to(device), attention_mask=b["attention_mask"].to(device), return_logits=True)
            out = {k: v.float() for k, v in out.items()}
            loss, logs = losses(out, {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}, args)
            (loss / args.grad_accum).backward()
            micro += 1
            state["pos"] += 1
            seen += len(b["source"])
            if micro % args.grad_accum:
                continue
            if args.clip_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)  # noqa: E702
            state["step"] += 1
            step = state["step"]
            if step % args.log_every == 0 or step == 1:
                dt = time.time() - t0
                rec = {"step": step, "epoch": state["epoch"], **logs, "lr": sched.get_last_lr()[0],
                       "clips_per_s": seen / dt, "elapsed_s": dt}
                if device.type == "cuda":
                    rec["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()  # noqa: E702
            if step % args.eval_every == 0 or step == total_steps:
                ev = evaluate(model, val_loader, device, amp_dtype, args)
                ev["step"] = step
                print("EVAL " + json.dumps(ev), flush=True)
                log.write(json.dumps({"eval": ev}) + "\n"); log.flush()  # noqa: E702
                if ev["val_loss"] < state["best_val"]:
                    state["best_val"] = ev["val_loss"]
                    model.save_pretrained(args.out / "best", safe_serialization=True)
                    (args.out / "best" / "val_metrics.json").write_text(json.dumps(ev, indent=2))
            if step % args.ckpt_every == 0 or step == total_steps:
                save_ckpt(ck, model, opt, sched, state)
            if step >= total_steps:
                break
        else:
            state["epoch"] += 1
            state["pos"] = 0
            continue
        break
    model.save_pretrained(args.out / "final", safe_serialization=True)
    save_ckpt(ck, model, opt, sched, state)
    print(f"done: {state['step']} steps in {time.time() - t0:.0f}s; final -> {args.out / 'final'}", flush=True)


if __name__ == "__main__":
    main()
