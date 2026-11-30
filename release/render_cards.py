"""Render the four model cards (24L/6L x dropin/auto) from eval and data artifacts.

Every number in a card comes from these files; nothing is typed by hand:
  --eval SIZE=DIR      eval.py output dir (eval_summary.json, eval_tables.md, predictions.parquet); repeatable.
                       audeering rows (audeering-24L / audeering-6L) are taken from whichever dir has them
                       (run_full.sh runs them in the 24L eval) after checking the test clip ids are identical.
  --manifest PATH      prep_data.py manifest.json (licences, provenance, split fractions, label spec, clip counts)
  --data-stats PATH    optional data_stats.py output (per source / CV locale clips, speakers, hours); without it
                       the data table falls back to the manifest's clip counts and test-set speaker counts.
  --train SIZE=DIR     optional train.py --out dir (args.json, best/val_metrics.json) for the recipe line
  --onnx SIZE=DIR      optional export_onnx.py output (onnx/*.onnx + parity.json): adds the ONNX section and
                       tags to that size's auto card
  --exports DIR        optional dir holding {SIZE}-{variant}/model.safetensors (parameter counts)

All metrics are recomputed from predictions.parquet with metrics.summarize (the same function eval.py uses),
and the overall / per-source / per-gender groups are cross-checked against eval_summary.json.

  python render_cards.py --eval 24L=../artifacts/eval/24L --eval 6L=../artifacts/eval/6L \
      --manifest ../artifacts/data/manifest.json --data-stats ../artifacts/eval/data_stats.json \
      --onnx 6L=../artifacts/onnx/6L-auto --out rendered/
Writes rendered/{24L,6L}-{dropin,auto}.md and prints a short summary.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from data_stats import cv_locale  # noqa: E402
from metrics import summarize  # noqa: E402
from repos import AUDEERING, GITHUB, PUBLISHED, SIZES, SPACE_ID, repo_id  # noqa: E402

GENDER_NAMES = {0: "female", 1: "male", 2: "child", -1: "unknown"}
SOURCE_ORDER = ["cv", "vctk", "speechocean", "libritts_r"]
SOURCES = {
    "cv": {"name": "Common Voice 27.0 (scripted speech)", "short": "Common Voice", "hub": None,
           "url": "https://commonvoice.mozilla.org", "labels": "self-reported age bracket and gender",
           "default_licence": "CC0-1.0", "attrib": "Common Voice by the Mozilla Foundation and its contributors (Ardila et al., 2020)"},
    "vctk": {"name": "VCTK 0.92", "short": "VCTK", "hub": "kth-tmh/vctk",
             "url": "https://doi.org/10.7488/ds/2645", "labels": "exact age, female/male",
             "default_licence": "CC-BY-4.0",
             "attrib": "CSTR VCTK Corpus 0.92, Centre for Speech Technology Research, University of Edinburgh (Yamagishi et al., 2019)"},
    "speechocean": {"name": "speechocean762", "short": "speechocean762", "hub": "mispeech/speechocean762",
                    "url": "https://www.openslr.org/101/", "labels": "exact age, female/male; under-13 speakers are the child class",
                    "default_licence": "CC-BY-4.0",
                    "attrib": "speechocean762 (Zhang et al., Interspeech 2021), OpenSLR SLR101"},
    "libritts_r": {"name": "LibriTTS-R", "short": "LibriTTS-R", "hub": "mythicinfinity/libritts_r",
                   "url": "https://www.openslr.org/141/", "labels": "female/male only (LibriSpeech speaker metadata)",
                   "default_licence": "CC-BY-4.0",
                   "attrib": "LibriTTS-R (Koizumi et al., Interspeech 2023), derived from LibriTTS / LibriSpeech / LibriVox"},
}
LOCALE_NAMES = {"en": "English", "es": "Spanish", "de": "German", "fr": "French", "ja": "Japanese", "ca": "Catalan",
                "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "pl": "Polish", "ru": "Russian", "zh-CN": "Chinese (China)"}
LICENCE_SLUG = {"CC0-1.0": "cc0-1.0", "CC-BY-4.0": "cc-by-4.0", "Apache-2.0": "apache-2.0"}


# ----------------------------------------------------------------------------- loading
def kv(items, what):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--{what} expects SIZE=PATH, got {it!r}")
        k, v = it.split("=", 1)
        if k not in SIZES:
            raise SystemExit(f"--{what}: size must be one of {SIZES}, got {k!r}")
        out[k] = Path(v)
    return out


def load_preds(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def finite(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def summ(rows: list[dict]) -> dict:
    """metrics.summarize on prediction rows (age_true NaN = no age label, as written by eval.py)."""
    if not rows:
        return {"n": 0}
    at = [r["age_true"] for r in rows]
    mask = [finite(a) for a in at]
    decade = [int(math.floor(a / 10.0)) if m else -1 for a, m in zip(at, mask)]
    out = summarize([r["age_pred"] for r in rows], [a if m else 0.0 for a, m in zip(at, mask)], mask, decade,
                    [[r["p_female"], r["p_male"], r["p_child"]] for r in rows], [int(r["gender_true"]) for r in rows])
    out["speakers"] = len({r["speaker"] for r in rows})
    return out


class Results:
    """Predictions of every model on one test set, keyed by our internal model names."""

    def __init__(self, evals: dict[str, Path]):
        self.by_model: dict[str, list[dict]] = {}
        self.meta: dict[str, dict] = {}
        self.ids: dict[str, set] = {}
        self.origin: dict[str, str] = {}
        for size, d in sorted(evals.items(), key=lambda kv_: SIZES.index(kv_[0])):
            summary = json.loads((d / "eval_summary.json").read_text())
            if not (d / "eval_tables.md").exists():
                raise SystemExit(f"{d}: eval_tables.md missing (incomplete eval.py output)")
            self.meta[size] = summary["meta"]
            preds = load_preds(d / "predictions.parquet")
            local = {}
            for r in preds:
                local.setdefault(r["model"], []).append(r)
            self._crosscheck(d, summary, local)
            for m, rows in local.items():
                key = {"ours": f"cis-{size}-dropin", "ours-auto": f"cis-{size}-auto"}.get(m, m)
                ids = {r["id"] for r in rows}
                if key in self.by_model:
                    if ids != self.ids[key]:
                        print(f"WARNING: {key} appears in two eval dirs with different clips; keeping {self.origin[key]}")
                    continue
                self.by_model[key], self.ids[key], self.origin[key] = rows, ids, size

    @staticmethod
    def _crosscheck(d, summary, local):
        """Our recomputation from predictions.parquet must equal eval.py's own tables."""
        tabs = summary["tables"]
        for gname, sec in tabs.items():
            for m, ref in sec.items():
                rows = local.get(m, [])
                if gname == "all":
                    sel = rows
                elif gname.startswith("source="):
                    sel = [r for r in rows if r["source"] == gname.split("=", 1)[1]]
                elif gname.startswith("gender="):
                    g = {v: k for k, v in GENDER_NAMES.items()}[gname.split("=", 1)[1]]
                    sel = [r for r in rows if int(r["gender_true"]) == g]
                else:
                    continue
                got = summ(sel)
                for k in ("n", "age_mae", "decade_acc", "gender_uar", "child_recall", "adult_fm_acc"):
                    a, b = got.get(k), ref.get(k)
                    if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-6):
                        raise SystemExit(f"{d}: cross-check failed for {m} {gname} {k}: parquet {a} vs summary {b}")

    def comparable(self, a: str, b: str) -> bool:
        return a in self.ids and b in self.ids and self.ids[a] == self.ids[b]

    def group(self, model, fn) -> dict:
        return summ([r for r in self.by_model.get(model, []) if fn(r)])


# ----------------------------------------------------------------------------- formatting
def f_mae(x):
    return "–" if not finite(x) else f"{x:.2f}"


def f_pct(x):
    return "–" if not finite(x) else f"{100 * x:.1f}%"


def f_int(x):
    return "–" if x is None else f"{int(x):,}"


def bold_best(vals: list, lower_better: bool) -> list[bool]:
    v = [x for x in vals if finite(x)]
    if len(v) < 2:
        return [False] * len(vals)
    best = min(v) if lower_better else max(v)
    return [finite(x) and abs(x - best) < 1e-12 for x in vals]


def table(header: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- card
class Card:
    def __init__(self, size, variant, res: Results, manifest, dstats, train_dir, onnx_dir, exports):
        self.size, self.variant, self.res = size, variant, res
        self.manifest, self.dstats, self.train_dir, self.onnx_dir = manifest, dstats, train_dir, onnx_dir
        self.exports = exports
        self.me = f"cis-{size}-{variant}"
        self.layers = int(size[:-1])
        if self.me not in res.by_model:
            raise SystemExit(f"no predictions for {self.me} (eval dir for {size} must include "
                             f"{'--ours' if variant == 'dropin' else '--ours-auto'})")
        self.peers = [m for m in ("audeering-24L", "audeering-6L") if res.comparable(self.me, m)]
        missing = [m for m in ("audeering-24L", "audeering-6L") if m in res.by_model and m not in self.peers]
        if missing:
            print(f"WARNING [{self.me}]: {missing} were evaluated on different clips; left out of the comparison")
        others = [f"cis-{size}-{'auto' if variant == 'dropin' else 'dropin'}",
                  f"cis-{'6L' if size == '24L' else '24L'}-{variant}"]
        # only link sibling repos that are actually published (repos.PUBLISHED)
        self.cis_peers = [m for m in others if res.comparable(self.me, m) and tuple(m.split("-")[1:]) in PUBLISHED]
        self.rows = res.by_model[self.me]

    # names / links
    def label(self, m, link=True):
        if m == self.me:
            return "**This model**"
        if m.startswith("audeering-"):
            sz = m.split("-")[1]
            return f"[audeering {sz}](https://huggingface.co/{AUDEERING[sz]}) †" if link else f"audeering {sz} †"
        _, sz, var = m.split("-")
        name = f"Cis Labs {sz} {'drop-in' if var == 'dropin' else 'AutoModel'}"
        return f"[{name}](https://huggingface.co/{repo_id(sz, var)})" if link else name

    def short(self, m):
        if m == self.me:
            return "this model"
        if m.startswith("audeering-"):
            return f"audeering {m.split('-')[1]}"
        _, sz, var = m.split("-")
        return f"Cis {sz} {'drop-in' if var == 'dropin' else 'auto'}"

    # ---- results tables
    def headline_models(self):
        return [self.me] + self.cis_peers + self.peers

    def breakdown_models(self):
        return [self.me] + self.peers

    def results_headline(self):
        cols = [("Age MAE (years) ↓", "age_mae", f_mae, True), ("Age decade accuracy ↑", "decade_acc", f_pct, False),
                ("Gender UAR ↑", "gender_uar", f_pct, False), ("Adult female/male accuracy ↑", "adult_fm_acc", f_pct, False),
                ("Child recall ↑", "child_recall", f_pct, False), ("Child precision ↑", "child_precision", f_pct, False)]
        models = self.headline_models()
        stats = {m: self.res.group(m, lambda r: True) for m in models}
        body = [[self.label(m)] for m in models]
        for _, key, fmt, low in cols:
            vals = [stats[m].get(key) for m in models]
            for i, (v, b) in enumerate(zip(vals, bold_best(vals, low))):
                body[i].append(f"**{fmt(v)}**" if b else fmt(v))
        return table(["Model"] + [c[0] for c in cols], body)

    def breakdown(self, groups: list[tuple[str, callable]], gender_col="Gender UAR", min_n=1, extra_cols=True):
        models = self.breakdown_models()
        multi = len(models) > 1
        head = ["Group", "Clips", "Speakers"] if extra_cols else ["Group", "Clips"]
        head += [f"Age MAE: {self.short(m)}" if multi else "Age MAE (years)" for m in models]
        head += [f"{gender_col}: {self.short(m)}" if multi else gender_col for m in models]
        body = []
        for gname, fn in groups:
            mine = self.res.group(self.me, fn)
            if mine["n"] < min_n:
                continue
            st = {m: self.res.group(m, fn) for m in models}
            row = [gname, f_int(mine["n"])] + ([f_int(mine.get("speakers"))] if extra_cols else [])
            maes = [st[m].get("age_mae") for m in models]
            uars = [st[m].get("gender_uar") for m in models]
            row += [f"**{f_mae(v)}**" if b else f_mae(v) for v, b in zip(maes, bold_best(maes, True))]
            row += [f"**{f_pct(v)}**" if b else f_pct(v) for v, b in zip(uars, bold_best(uars, False))]
            body.append(row)
        return table(head, body)

    def sources_present(self):
        have = {r["source"] for r in self.rows}
        return [s for s in SOURCE_ORDER if s in have] + sorted(have - set(SOURCE_ORDER))

    def results_by_source(self):
        groups = [(SOURCES.get(s, {}).get("short", s), (lambda s: lambda r: r["source"] == s)(s))
                  for s in self.sources_present()]
        groups.append(("All held-out clips", lambda r: True))
        return self.breakdown(groups)

    def locales(self):
        return sorted({cv_locale(r["id"]) for r in self.rows if r["source"] == "cv"})

    def results_by_language(self):
        locs = self.locales()
        if not locs:
            return "*No Common Voice clips in this test set.*"
        groups = [(f"{LOCALE_NAMES.get(l, l)} (`{l}`)", (lambda l: lambda r: r["source"] == "cv" and cv_locale(r["id"]) == l)(l))
                  for l in locs]
        return self.breakdown(groups)

    def results_by_decade(self):
        decs = sorted({int(math.floor(r["age_true"] / 10)) for r in self.rows if finite(r["age_true"])})
        groups = [(f"{10 * d}–{10 * d + 9}" if d < 9 else "90+",
                   (lambda d: lambda r: finite(r["age_true"]) and int(math.floor(r["age_true"] / 10)) == d)(d)) for d in decs]
        return self.breakdown(groups)

    def results_by_gender(self):
        groups = [(GENDER_NAMES[g], (lambda g: lambda r: int(r["gender_true"]) == g)(g)) for g in (0, 1, 2, -1)]
        return self.breakdown(groups, gender_col="Recall")

    # ---- headline sentence (neutral: numbers only)
    def headline_sentence(self):
        a = self.res.group(self.me, lambda r: True)
        n_spk = a.get("speakers")
        # adult female/male accuracy and child recall are reported separately: a 3-class UAR alone would let the
        # child class (where the reference models are weak) dominate the comparison
        parts = [f"On {f_int(a['n'])} held-out clips from {f_int(n_spk)} speakers that were not used in training, this "
                 f"model's age error is **{f_mae(a.get('age_mae'))} years** (mean absolute error), its adult female/male "
                 f"accuracy is **{f_pct(a.get('adult_fm_acc'))}** and it recognises **{f_pct(a.get('child_recall'))}** of "
                 f"child clips"]
        if self.peers:
            cmp = []
            for m in self.peers:
                s = self.res.group(m, lambda r: True)
                cmp.append(f"{self.short(m)}: {f_mae(s.get('age_mae'))} years, {f_pct(s.get('adult_fm_acc'))}, "
                           f"{f_pct(s.get('child_recall'))}")
            parts.append(" (" + "; ".join(cmp) + ")")
        return ("".join(parts) + ". The test speakers come from the same corpora as the training data, so read the "
                "comparison with the note under the results table. Full breakdowns by source, language, age and gender "
                "are below.")

    def comparison_note(self):
        if not self.peers:
            return ("The audeering checkpoints have not been scored on this test set; only Cis Labs models are shown.")
        return ("† audeering checkpoints evaluated for comparison only; CC-BY-NC-SA weights, not redistributed. They "
                "were run with the class from their model card on exactly the same clips, at batch size 1 in fp32. "
                "Their training data includes part of Common Voice "
                "([arXiv 2306.16962](https://arxiv.org/abs/2306.16962)), so some of our held-out Common Voice speakers "
                "may be in their training set; their Common Voice rows may be optimistic. In the other direction, our "
                "test speakers are new but come from the same corpora and recording conditions as our training data, "
                "while audeering trained on other corpora (aGender, Common Voice, TIMIT, VoxCeleb2): this comparison is "
                "in-domain for this model and partly out-of-domain for theirs, and part of the gap is domain match. "
                "VCTK, where audeering 24L has the lower age error, is the clearest example that the gap is not "
                "uniform.")

    # ---- data
    def licence(self, s):
        return (self.manifest.get("licences") or {}).get(s) or (self.dstats or {}).get("licences", {}).get(s) \
            or SOURCES.get(s, {}).get("default_licence", "unknown")

    def provenance(self, s):
        return (self.manifest.get("provenance") or {}).get(s) or (self.dstats or {}).get("provenance", {}).get(s, "")

    def train_sources(self):
        lic = self.manifest.get("licences") or {}
        return [s for s in SOURCE_ORDER if s in lic] + sorted(set(lic) - set(SOURCE_ORDER) - {"synthetic"})

    def split_counts(self, s, split):
        if self.dstats and s in self.dstats.get("by_source", {}):
            return self.dstats["by_source"][s].get(split, {})
        c = (self.manifest.get("written") or {}).get(f"{s}:{split}")
        return {"clips": c} if c is not None else {}

    def data_table(self):
        body = []
        tot = {"train": 0, "hours": 0.0}
        for s in self.train_sources():
            info = SOURCES.get(s, {"name": s, "url": "", "labels": ""})
            tr, te = self.split_counts(s, "train"), self.split_counts(s, "test")
            if not te.get("speakers"):
                te = dict(te, speakers=len({r["speaker"] for r in self.rows if r["source"] == s}) or None)
            name = f"[{info['name']}]({info['url']})" if info.get("url") else info["name"]
            hours = tr.get("hours")
            body.append([name, self.licence(s), info.get("labels", ""), f_int(tr.get("clips")), f_int(tr.get("speakers")),
                         "–" if hours is None else f"{hours:,.1f}", f_int(te.get("clips")), f_int(te.get("speakers"))])
            tot["train"] += tr.get("clips") or 0
            tot["hours"] += hours or 0.0
        body.append(["**Total**", "", "", f"**{tot['train']:,}**", "", f"**{tot['hours']:,.1f}**" if tot["hours"] else "–",
                     "", ""])
        return table(["Source", "Licence", "Labels used", "Train clips", "Train speakers", "Train hours",
                      "Test clips", "Test speakers"], body, ["l", "l", "l", "r", "r", "r", "r", "r"])

    def cv_locale_table(self):
        if "cv" not in self.train_sources():
            return "*Common Voice was not part of this training run.*"
        by = (self.dstats or {}).get("cv_by_locale")
        if by:
            body = [[f"{LOCALE_NAMES.get(l, l)} (`{l}`)", f_int(d.get("train", {}).get("clips")),
                     f_int(d.get("train", {}).get("speakers")), f_int(d.get("test", {}).get("clips")),
                     f_int(d.get("test", {}).get("speakers"))] for l, d in sorted(by.items())]
            return table(["Locale", "Train clips", "Train speakers", "Test clips", "Test speakers"], body)
        body = []
        for l in self.locales():
            rr = [r for r in self.rows if r["source"] == "cv" and cv_locale(r["id"]) == l]
            body.append([f"{LOCALE_NAMES.get(l, l)} (`{l}`)", f_int(len(rr)), f_int(len({r['speaker'] for r in rr}))])
        return table(["Locale", "Test clips", "Test speakers"], body)

    def cv_version(self):
        prov = self.provenance("cv")
        m = re.search(r"cv-corpus-[\w.-]+", prov)
        return m.group(0) if m else (self.manifest.get("args", {}).get("cv_version") or "")

    def languages(self):
        langs = set(self.locales())
        by = (self.dstats or {}).get("cv_by_locale") or {}
        langs |= set(by)
        m = re.search(r"locales=\[([^\]]*)\]", self.provenance("cv"))
        if m:
            langs |= {x.strip(" '\"") for x in m.group(1).split(",") if x.strip(" '\"")}
        langs.add("en")
        langs.discard("unknown")
        return ["en"] + sorted(langs - {"en"})

    def label_table(self):
        spec = self.manifest.get("label_spec", {})
        mids = spec.get("cv_age_midpoints", {})
        body = [[f"`{k}`", f"{v[0]:g}" if isinstance(v, (list, tuple)) else str(v)] for k, v in mids.items()]
        return table(["Common Voice `age`", "Age target (years)"], body, ["l", "r"]) if body else "*Label spec not in manifest.*"

    def child_rule(self):
        rule = self.manifest.get("label_spec", {}).get("child_rule", "")
        m = re.search(r"<=\s*(\d+)", rule)
        return f"age < {int(m.group(1)) + 1}" if m else rule

    def cv_gender_values(self):
        g = self.manifest.get("label_spec", {}).get("cv_gender_map", {})
        return ", ".join(f"`{k}` → {'female' if v == 'f' else 'male'}" for k, v in g.items())

    def provenance_list(self):
        out = []
        for s in self.train_sources():
            out.append(f"- **{SOURCES.get(s, {}).get('name', s)}** ({self.licence(s)}): {self.provenance(s)}")
        return "\n".join(out)


    def data_summary(self):
        parts = []
        for s in self.train_sources():
            info = SOURCES.get(s, {"short": s})
            extra = ""
            if s == "cv":
                locs = [l for l in self.languages() if l in set(self.locales()) | set((self.dstats or {}).get("cv_by_locale", {}))]
                extra = f", {len(locs)} languages" if locs else ""
            if s == "speechocean":
                extra = ", the source of the child class"
            if s == "libritts_r":
                extra = ", gender only"
            parts.append(f"{info.get('short', s)} ({self.licence(s)}{extra})")
        if not parts:
            return "see Training data"
        return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]

    def attribution(self):
        out = []
        for s in self.train_sources():
            info = SOURCES.get(s, {})
            out.append(f"{info.get('attrib', info.get('name', s))}, {self.licence(s)}")
        return "; ".join(out) + "."

    def age_bias_txt(self):
        """Limitation bullet on age bias: mean signed error (pred - true) in the youngest and oldest well-populated
        age groups of the test set (child class excluded). Heading and wording follow the sign of the numbers."""
        rows = [r for r in self.rows if finite(r["age_true"]) and int(r["gender_true"]) != 2]
        if not rows:
            return "**Age error varies with age.** See the by-age table."
        dec = lambda r: int(math.floor(r["age_true"] / 10))  # noqa: E731
        counts = {}
        for r in rows:
            counts[dec(r)] = counts.get(dec(r), 0) + 1
        big = sorted(d for d, n in counts.items() if n >= 20) or sorted(counts)
        lo, hi = big[0], big[-1]

        def bias(d):
            e = [r["age_pred"] - r["age_true"] for r in rows if dec(r) == d]
            return float(np.mean(e)), len(e)

        (b_lo, n_lo), (b_hi, n_hi) = bias(lo), bias(hi)
        lab = lambda d: f"{10 * d}–{10 * d + 9}" if d < 9 else "90+"  # noqa: E731
        txt = (f"On the test set, the mean signed age error (prediction minus label) is {b_lo:+.1f} years for speakers "
               f"labelled {lab(lo)} ({n_lo:,} clips)")
        if hi != lo:
            txt += f" and {b_hi:+.1f} years for {lab(hi)} ({n_hi:,} clips)"
        if hi != lo and b_lo > 0 > b_hi:
            return ("**Age estimates pull toward the middle.** " + txt + ": young voices are estimated older and old "
                    "voices younger, so treat estimates at the ends of the range with care. See the by-age table.")
        return "**Age error varies with age.** " + txt + ". See the by-age table."

    # ---- protocol
    def protocol_facts(self):
        meta = self.res.meta.get(self.res.origin[self.me], {})
        args = self.manifest.get("args", {})
        fr = self.manifest.get("split_fracs", {})
        fr_txt = ", ".join(f"{SOURCES.get(k, {}).get('short', k)} {100 * v[1]:g}%" for k, v in fr.items()
                           if k in self.train_sources()) or ""
        default = fr.get("default")
        if default:
            fr_txt = (fr_txt + ", " if fr_txt else "") + f"other sources {100 * default[1]:g}%"
        dtype = str(meta.get("dtype", "")).replace("torch.", "")
        return (f"- Test split `{meta.get('split', 'test')}`: speakers assigned by a salted hash of (source, speaker), so no test "
                f"speaker appears in training or validation (test share by source: {fr_txt}).\n"
                f"- At most {args.get('eval_per_speaker', '–')} clips per test speaker; clips are {args.get('min_seconds', '–')} "
                f"to {args.get('max_seconds', '–')} s (longer clips keep their centre {args.get('max_seconds', '–')} s).\n"
                f"- Every model runs clip by clip at batch size 1 in {dtype or 'float32'}, on the full stored clip, through "
                f"the feature extractor with `do_normalize=True` and no attention mask: the way the consumers of these "
                f"models call them.\n"
                f"- {f_int(len(self.rows))} test clips in total. Age metrics use clips with an age label, gender metrics clips "
                f"with a gender label; Common Voice ages are bracket midpoints (table above).")

    def train_recipe(self):
        d = self.train_dir
        if not d or not (d / "args.json").exists():
            return ("Fine-tuned from `facebook/wav2vec2-large-robust` with the recipe of audeering's paper: Adam, "
                    "concordance (CCC) loss on age/100 plus cross-entropy on the 3-way gender label, with the CNN feature "
                    "encoder frozen.")
        a = json.loads((d / "args.json").read_text())
        if str(a.get("layers")) != str(self.layers) and a.get("tiny") != "True":
            raise SystemExit(f"--train {self.size}={d}: args.json has layers={a.get('layers')}, card is {self.layers}L")
        vm = {}
        if (d / "best" / "val_metrics.json").exists():
            vm = json.loads((d / "best" / "val_metrics.json").read_text())
        step = f", best validation checkpoint at step {f_int(vm['step'])}" if vm.get("step") else ""
        return (f"Fine-tuned from `facebook/wav2vec2-large-robust` (first {a.get('layers', self.layers)} transformer layers) "
                f"with the recipe of audeering's paper: Adam at lr {a.get('lr')} ({a.get('schedule')} schedule, "
                f"{a.get('warmup_steps')} warm-up steps), batch size {a.get('batch_size')}, {a.get('epochs')} epochs{step}; "
                f"{a.get('age_loss', 'ccc').upper()} loss on age/100 plus cross-entropy on the 3-way gender label; random "
                f"{a.get('max_seconds')} s crops; CNN feature encoder frozen; decade x gender cells re-weighted with power "
                f"{a.get('balance_power')}. " + (
                    f"The linear AutoModel head is trained jointly (loss weight {a.get('aux_weight')})." if self.variant == "auto" else
                    f"An auxiliary linear head on the same pooled features is trained jointly (loss weight "
                    f"{a.get('aux_weight')}) and is not part of this checkpoint."))

    def n_params(self):
        if not self.exports:
            return None
        p = self.exports / f"{self.size}-{self.variant}" / "model.safetensors"
        if not p.exists():
            return None
        with open(p, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(n))
        return sum(int(np.prod(v["shape"])) for k, v in hdr.items() if k != "__metadata__")

    def params_txt(self):
        n = self.n_params()
        if not n:
            return ""
        return f"{n / 1e6:.0f}M parameters, " if n >= 1e7 else f"{n / 1e6:.2f}M parameters, "

    # ---- onnx
    def onnx_section(self):
        d = self.onnx_dir
        if self.variant != "auto" or not d or not (d / "parity.json").exists():
            return ""
        par = json.loads((d / "parity.json").read_text())
        size = lambda f: (d / "onnx" / f).stat().st_size / 1e6 if (d / "onnx" / f).exists() else None  # noqa: E731
        s32, s8 = size("model.onnx"), size("model_quantized.onnx")
        q, f = par.get("int8", {}), par.get("fp32", {})
        space = (f" It powers the [in-browser demo](https://huggingface.co/spaces/{SPACE_ID})."
                 if self.size == "6L" else "")
        return f"""### ONNX and in-browser use

`onnx/model.onnx` (fp32, {s32:,.1f} MB) and `onnx/model_quantized.onnx` (dynamic int8, {s8:,.1f} MB) run with ONNX Runtime and
[transformers.js](https://github.com/huggingface/transformers.js).{space} Input `input_values` is 16 kHz mono audio
normalized to zero mean and unit variance (what `Wav2Vec2FeatureExtractor` does); output `logits` has the same 4 values.
Against PyTorch on {par.get('n_inputs')} random clips of {par.get('lengths_s')} s: fp32 max age difference
{f.get('max_age_years_diff', float('nan')):.4f} years and max gender-probability difference {f.get('max_prob_diff', float('nan')):.5f};
int8 {q.get('max_age_years_diff', float('nan')):.2f} years and {q.get('max_prob_diff', float('nan')):.3f}.

```js
import {{ AutoModelForAudioClassification, Tensor }} from "@huggingface/transformers";
const model = await AutoModelForAudioClassification.from_pretrained("{repo_id(self.size, 'auto')}", {{ dtype: "q8" }});
// wav: Float32Array, 16 kHz mono, normalized to zero mean / unit variance
const {{ logits }} = await model({{ input_values: new Tensor("float32", wav, [1, wav.length]) }});
const [age, f, m, c] = logits.data;               // age * 100 = years; softmax over [f, m, c]
```
"""

    # ---- yaml
    def front_matter(self):
        dsets = [SOURCES[s]["hub"] for s in self.train_sources() if SOURCES.get(s, {}).get("hub")]
        tags = ["audio", "speech", "wav2vec2", "age-estimation", "gender-classification", "speaker-age",
                "speaker-gender", "audeering-compatible"]
        if self.variant == "auto":
            tags += ["localai"]
            if self.onnx_section():
                tags += ["onnx", "transformers.js"]
        else:
            tags += ["voice-detect"]
        L = ["---", "license: apache-2.0", "base_model: facebook/wav2vec2-large-robust", "pipeline_tag: audio-classification",
             "library_name: transformers", "language:"] + [f"- {l}" for l in self.languages()]
        L += ["datasets:"] + [f"- {d}" for d in dsets]
        L += ["tags:"] + [f"- {t}" for t in tags]
        L += self.model_index()
        L.append("---")
        return "\n".join(L)

    def model_index(self):
        name = repo_id(self.size, self.variant).split("/")[1]
        L = ["model-index:", f"- name: {name}", "  results:"]
        groups = [("all", "Held-out speakers, all sources", "cis-labs-age-gender-test", lambda r: True)]
        for s in self.sources_present():
            info = SOURCES.get(s, {"name": s, "hub": None})
            dname = info["name"] + (f" ({self.cv_version()})" if s == "cv" and self.cv_version() else "") + ", held-out speakers"
            groups.append((s, dname, info.get("hub") or ("common_voice" if s == "cv" else s),
                           (lambda s: lambda r: r["source"] == s)(s)))
        for key, dname, dtype, fn in groups:
            st = self.res.group(self.me, fn)
            mets = [("mae", "Age MAE (years)", st.get("age_mae"), 2), ("accuracy", "Age decade accuracy", st.get("decade_acc"), 4),
                    ("recall", "Gender UAR (macro recall)", st.get("gender_uar"), 4),
                    ("accuracy", "Adult female/male accuracy", st.get("adult_fm_acc"), 4),
                    ("recall", "Child recall", st.get("child_recall"), 4)]
            mets = [m for m in mets if finite(m[2])]
            if not mets:
                continue
            L += ["  - task:", "      type: audio-classification", "      name: Speaker age and gender estimation",
                  "    dataset:", f"      name: {json.dumps(dname)}", f"      type: {dtype}", "      split: test", "    metrics:"]
            for t, n, v, nd in mets:
                L += [f"    - type: {t}", f"      name: {n}", f"      value: {round(float(v), nd)}"]
        return L

    # ---- render
    def values(self):
        other = "6L" if self.size == "24L" else "24L"
        return {
            "front_matter": self.front_matter(), "repo_id": repo_id(self.size, self.variant),
            "repo_name": repo_id(self.size, self.variant).split("/")[1],
            "dropin_id": repo_id(self.size, "dropin"), "auto_id": repo_id(self.size, "auto"),
            "other_size_id": repo_id(other, self.variant), "layers": str(self.layers), "other_layers": other[:-1],
            "audeering_id": AUDEERING[self.size], "github": GITHUB, "space_url": f"https://huggingface.co/spaces/{SPACE_ID}",
            "params": self.params_txt(), "headline_sentence": self.headline_sentence(),
            "results_headline": self.results_headline(), "results_by_source": self.results_by_source(),
            "results_by_language": self.results_by_language(), "results_by_decade": self.results_by_decade(),
            "results_by_gender": self.results_by_gender(), "comparison_note": self.comparison_note(),
            "data_table": self.data_table(), "cv_locale_table": self.cv_locale_table(), "label_table": self.label_table(),
            "child_rule": self.child_rule(), "cv_gender_values": self.cv_gender_values(),
            "cv_version": self.cv_version() or "Common Voice", "provenance_list": self.provenance_list(),
            "protocol_facts": self.protocol_facts(), "train_recipe": self.train_recipe(), "onnx_section": self.onnx_section(),
            "data_summary": self.data_summary(), "attribution": self.attribution(), "age_bias_txt": self.age_bias_txt(),
            "languages_txt": ", ".join(LOCALE_NAMES.get(l, l) for l in self.languages()),
        }

    def render(self, template: str) -> str:
        vals = self.values()

        def sub(m):
            k = m.group(1)
            if k not in vals:
                raise SystemExit(f"template placeholder {{{{{k}}}}} has no value")
            return vals[k]

        template = template.replace("{{common}}", (HERE / "card_common.md").read_text())
        out = re.sub(r"\{\{\s*([a-z_]+)\s*\}\}", sub, template)
        out = re.sub(r"\n{3,}", "\n\n", out)
        left = re.findall(r"\{\{[^}]*\}\}", out)
        if left:
            raise SystemExit(f"unrendered placeholders: {left}")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="append", required=True, metavar="SIZE=DIR")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--data-stats", type=Path)
    ap.add_argument("--train", action="append", metavar="SIZE=DIR")
    ap.add_argument("--onnx", action="append", metavar="SIZE=DIR")
    ap.add_argument("--exports", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "rendered")
    a = ap.parse_args()
    evals, trains, onnx = kv(a.eval, "eval"), kv(a.train, "train"), kv(a.onnx, "onnx")
    manifest = json.loads(a.manifest.read_text())
    dstats = json.loads(a.data_stats.read_text()) if a.data_stats else None
    res = Results(evals)
    a.out.mkdir(parents=True, exist_ok=True)
    templates = {v: (HERE / f"card_{v}.md").read_text() for v in ("dropin", "auto")}
    for size in evals:
        for variant in ("dropin", "auto"):
            if f"cis-{size}-{variant}" not in res.by_model:
                print(f"skip {size}-{variant}: not in the eval output")
                continue
            card = Card(size, variant, res, manifest, dstats, trains.get(size), onnx.get(size), a.exports)
            text = card.render(templates[variant])
            p = a.out / f"{size}-{variant}.md"
            p.write_text(text)
            print(f"wrote {p} ({len(text):,} chars; compared with {card.peers or 'no audeering run'})")


if __name__ == "__main__":
    main()
