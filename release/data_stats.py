"""Aggregate training/eval data counts from prep_data.py shards, for the model cards.

Reads only the label parquet files (no audio), so it is cheap to run on the VM next to /content/data.
Output is aggregate counts only (no clip ids, no speaker ids), safe to bring back to the Mac and publish:

  {"by_source": {source: {split: {clips, speakers, hours, age_clips, gender: {female, male, child, unknown}}}},
   "cv_by_locale": {locale: {split: {clips, speakers, hours}}},
   "licences": {source: licence}, "provenance": {source: provenance}}

  python release/data_stats.py --data /content/data --out /content/eval/data_stats.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

GENDER = {0: "female", 1: "male", 2: "child", -1: "unknown"}
CV_ID = re.compile(r"common_voice_([A-Za-z0-9-]+?)_\d+\.(?:mp3|wav|flac|ogg)$")


def cv_locale(clip_id: str, lang: str | None = None) -> str:
    """Locale of a Common Voice clip: from the clip file name (common_voice_<locale>_<n>.mp3), else `lang`."""
    m = CV_ID.search(clip_id or "")
    if m:
        return m.group(1)
    return lang or "unknown"


def collect(data: Path) -> dict:
    import pyarrow.parquet as pq

    acc = defaultdict(lambda: {"clips": 0, "speakers": set(), "samples": 0, "age_clips": 0,
                               "gender": defaultdict(int)})
    loc = defaultdict(lambda: {"clips": 0, "speakers": set(), "samples": 0})
    lic, prov = {}, {}
    files = sorted(data.glob("*-[0-9][0-9][0-9][0-9][0-9].parquet"))
    if not files:
        raise SystemExit(f"no shard parquet files in {data}")
    cols = ["id", "source", "speaker", "split", "num_samples", "age_mask", "gender", "lang", "licence", "provenance"]
    for p in files:
        t = pq.read_table(p, columns=cols).to_pydict()
        for i in range(len(t["id"])):
            src, split = t["source"][i], t["split"][i]
            a = acc[(src, split)]
            a["clips"] += 1
            a["speakers"].add(t["speaker"][i])
            a["samples"] += int(t["num_samples"][i])
            a["age_clips"] += int(t["age_mask"][i])
            a["gender"][GENDER.get(int(t["gender"][i]), "unknown")] += 1
            lic.setdefault(src, t["licence"][i])
            prov.setdefault(src, t["provenance"][i])
            if src == "cv":
                l = loc[(cv_locale(t["id"][i], t["lang"][i]), split)]
                l["clips"] += 1
                l["speakers"].add(t["speaker"][i])
                l["samples"] += int(t["num_samples"][i])

    def fin(d):
        out = {"clips": d["clips"], "speakers": len(d["speakers"]), "hours": round(d["samples"] / 16000 / 3600, 2)}
        if "age_clips" in d:
            out["age_clips"] = d["age_clips"]
            out["gender"] = {g: d["gender"].get(g, 0) for g in GENDER.values()}
        return out

    by_source, by_loc = defaultdict(dict), defaultdict(dict)
    for (s, sp), d in sorted(acc.items()):
        by_source[s][sp] = fin(d)
    for (l, sp), d in sorted(loc.items()):
        by_loc[l][sp] = fin(d)
    return {"by_source": by_source, "cv_by_locale": by_loc, "licences": lic, "provenance": prov,
            "n_shard_files": len(files)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    stats = collect(a.data)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({s: {sp: v["clips"] for sp, v in d.items()} for s, d in stats["by_source"].items()}, indent=2))


if __name__ == "__main__":
    main()
