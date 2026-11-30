"""Shared metrics and shard dataset for train.py / eval.py."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

GENDERS = ("female", "male", "child")


def summarize(age_pred, age_true, age_mask, decade_true, gender_prob, gender_true) -> dict:
    """age_* in years; gender_prob [N,3] (female, male, child); gender_true -1 = unknown."""
    age_pred, age_true = np.asarray(age_pred, float), np.asarray(age_true, float)
    age_mask, decade_true = np.asarray(age_mask, bool), np.asarray(decade_true, int)
    gender_prob, gender_true = np.asarray(gender_prob, float).reshape(-1, 3), np.asarray(gender_true, int)
    out = {"n": int(len(age_pred))}
    if age_mask.any():
        err = np.abs(age_pred[age_mask] - age_true[age_mask])
        out["age_mae"] = float(err.mean())
        out["n_age"] = int(age_mask.sum())
        dm = age_mask & (decade_true >= 0)
        if dm.any():
            pd = np.clip(np.floor(age_pred[dm] / 10.0), 0, 9).astype(int)
            out["decade_acc"] = float((pd == decade_true[dm]).mean())
    gm = gender_true >= 0
    if gm.any():
        pred = gender_prob[gm].argmax(1)
        tru = gender_true[gm]
        recalls = {GENDERS[c]: float((pred[tru == c] == c).mean()) for c in range(3) if (tru == c).any()}
        out["gender_uar"] = float(np.mean(list(recalls.values())))
        out["gender_acc"] = float((pred == tru).mean())
        out["recall"] = recalls
        out["n_gender"] = int(gm.sum())
        if "child" in recalls:
            out["child_recall"] = recalls["child"]
        child_pred = pred == 2
        if child_pred.any():
            out["child_precision"] = float((tru[child_pred] == 2).mean())
        adult = (tru == 0) | (tru == 1)
        if adult.any():  # binary sex accuracy on adults, ignoring the child column
            fm = gender_prob[gm][adult][:, :2].argmax(1)
            out["adult_fm_acc"] = float((fm == tru[adult]).mean())
    return out


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


class ShardDataset:
    """Random-access view over prep_data.py shards (memmapped int16 + parquet labels)."""

    def __init__(self, data_dir, split: str, sources=None, limit=None):
        import pyarrow.parquet as pq

        self.rows, self.mm = [], {}
        for p in sorted(Path(data_dir).glob(f"{split}-*.parquet")):
            mm = np.memmap(p.with_suffix(".i16"), dtype=np.int16, mode="r")
            self.mm[p.stem] = mm
            for r in pq.read_table(p).to_pylist():
                if sources and r["source"] not in sources:
                    continue
                r["shard"] = p.stem
                self.rows.append(r)
        if limit:
            rng = np.random.default_rng(0)
            idx = rng.permutation(len(self.rows))[:limit]
            self.rows = [self.rows[i] for i in sorted(idx)]

    def __len__(self):
        return len(self.rows)

    def audio(self, i) -> np.ndarray:
        r = self.rows[i]
        return np.asarray(self.mm[r["shard"]][r["offset"]: r["offset"] + r["num_samples"]], dtype=np.float32) / 32768.0
