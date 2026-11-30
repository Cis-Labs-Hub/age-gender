"""CPU end-to-end test of the release tooling with a tiny random model (no downloads, no GPU, no audeering run).

Builds a fixture data dir with prep_data.py's own Rec/ShardWriter (sources cv in six locales with real-shaped clip
names, vctk, speechocean with children, libritts_r gender-only; synthetic tones), trains train.py --tiny for a few
steps, exports dropin + auto, runs eval.py, fakes audeering-24L / audeering-6L rows in a *copy* of the eval output
(through eval.tables, so the summary is real-shaped), runs data_stats.py, renders all four cards, validates their
YAML with huggingface_hub, dry-runs publish.py, and exports + parity-checks ONNX for the tiny auto model.

  python test_release.py --work /path/to/scratch      (exit code 0 = all checks passed)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(HERE))
RESULTS: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def run(cmd, **kw):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:])
    return p


def build_fixture(out: Path):
    import prep_data as P

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    recs = []
    cv_brackets = list(P.CV_AGE)

    def tone(f0, secs):
        t = np.arange(int(P.SR * secs)) / P.SR
        return (0.3 * np.sin(2 * np.pi * f0 * t) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)

    n = 0
    for loc in ("en", "es", "de", "fr", "ja", "ca"):
        for s in range(14):
            sex = "f" if s % 2 else "m"
            br = cv_brackets[s % len(cv_brackets)]
            for u in range(3):
                n += 1
                r = P.Rec("cv", f"{loc}client{s:03d}", f"common_voice_{loc}_{4000000 + n}.mp3",
                          ("array", tone(120 + 60 * (sex == "f") + s, rng.uniform(1.2, 3.0)), P.SR), sex=sex, lang=loc,
                          extra={"cv_gender": "female_feminine" if sex == "f" else "male_masculine"})
                if s % 5 == 4:  # some clips: gender only, no age
                    r.extra["cv_gender"] = r.extra["cv_gender"]
                else:
                    r.age_years, r.age_decade = P.CV_AGE[br]
                    r.age_bin = br
                if s % 7 == 6:  # non-binary value: age only
                    r.sex, r.extra["cv_gender"] = "", "do_not_wish_to_say"
                recs.append(r)
    for s in range(20):
        sex = "f" if s % 2 else "m"
        for u in range(3):
            r = P.Rec("vctk", f"p{225 + s}", f"p{225 + s}_{u:03d}_mic1", ("array", tone(110 + 5 * s, 2.0), P.SR), sex=sex)
            P.exact_age(r, 18 + s)
            recs.append(r)
    for s in range(24):
        sex = "f" if s % 2 else "m"
        age = 6 + s if s < 12 else 20 + s
        for u in range(3):
            r = P.Rec("speechocean", f"{1000 + s}", f"train-{s:03d}{u}", ("array", tone(250 - 4 * s, 1.5), P.SR),
                      sex=sex, lang="en-L2zh")
            P.exact_age(r, age)
            recs.append(r)
    for s in range(16):
        for u in range(3):
            recs.append(P.Rec("libritts_r", f"{100 + s}", f"{100 + s}_{u}", ("array", tone(100 + 9 * s, 2.5), P.SR),
                              sex="f" if s % 2 else "m"))
    fracs = {"default": (0.15, 0.35), "speechocean": (0.15, 0.4), "vctk": (0.15, 0.35)}
    P.assign_splits(recs, fracs, "fixture")
    writers = {s: P.ShardWriter(out, s, 1 << 30) for s in ("train", "val", "test")}
    stats = Counter()
    for r in recs:
        rec, pcm, err = P._work((r, 10.0, 1.0))
        assert err is None, err
        writers[r.split].add(rec, pcm)
        stats[f"{r.source}:{r.split}"] += 1
    for w in writers.values():
        w.close()
    srcs = ["cv", "vctk", "speechocean", "libritts_r"]
    prov = dict(P.PROVENANCE)
    prov["cv"] += " cv-corpus-27.0-2026-09-11 locales=['en', 'es', 'de', 'fr', 'ja', 'ca']"
    manifest = {
        "args": {"eval_per_speaker": 8, "min_seconds": 1.0, "max_seconds": 10.0, "cv_version": "cv-corpus-27.0-2026-09-11"},
        "licences": {s: P.LICENCES[s] for s in srcs}, "provenance": {s: prov.get(s, "") for s in srcs},
        "written": dict(sorted(stats.items())), "speakers": {}, "split_fracs": fracs,
        "label_spec": {"gender": {0: "female", 1: "male", 2: "child", -1: "unknown"},
                       "child_rule": f"age <= {P.CHILD_MAX_AGE}", "cv_age_midpoints": P.CV_AGE, "cv_gender_map": P.CV_GENDER},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def fake_audeering(eval_dir: Path, data: Path, out: Path):
    """Copy an eval dir and add audeering-24L / audeering-6L as noisy copies of 'ours', via eval.tables()."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import eval as E
    from metrics import ShardDataset

    shutil.copytree(eval_dir, out, dirs_exist_ok=True)
    ds = ShardDataset(data, "test")
    idx = {r["id"]: i for i, r in enumerate(ds.rows)}
    flat = pq.read_table(eval_dir / "predictions.parquet").to_pylist()
    results = {}
    for r in flat:
        results.setdefault(r["model"], []).append({"i": idx[r["id"]], "age": r["age_pred"],
                                                   "g": [r["p_female"], r["p_male"], r["p_child"]]})
    rng = np.random.default_rng(5)
    for tag, noise in (("audeering-24L", 3.0), ("audeering-6L", 6.0)):
        preds = []
        for p in results["ours"]:
            g = np.abs(np.asarray(p["g"]) + rng.normal(0, 0.2, 3))
            preds.append({"i": p["i"], "age": p["age"] + rng.normal(0, noise), "g": (g / g.sum()).tolist()})
        results[tag] = preds
    summary, md = E.tables(results, ds)
    meta = json.loads((eval_dir / "eval_summary.json").read_text())["meta"]
    meta["models"]["audeering"] = "audeering/wav2vec2-large-robust-24-ft-age-gender,audeering/wav2vec2-large-robust-6-ft-age-gender (FAKE: test fixture)"
    (out / "eval_summary.json").write_text(json.dumps({"meta": meta, "tables": summary}, indent=2))
    (out / "eval_tables.md").write_text(md + "\n")
    rows = [{"model": m, "id": ds.rows[p["i"]]["id"], "source": ds.rows[p["i"]]["source"], "speaker": ds.rows[p["i"]]["speaker"],
             "age_pred": p["age"], "p_female": p["g"][0], "p_male": p["g"][1], "p_child": p["g"][2],
             "age_true": ds.rows[p["i"]]["age_years"], "gender_true": ds.rows[p["i"]]["gender"]}
            for m, preds in results.items() for p in preds]
    pq.write_table(pa.Table.from_pylist(rows), out / "predictions.parquet")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--space", action="store_true", help="also run test_space.py (needs playwright + a Chromium)")
    a = ap.parse_args()
    W = a.work
    shutil.rmtree(W / "t", ignore_errors=True)
    T = W / "t"
    py = sys.executable

    manifest = build_fixture(T / "data")
    check("fixture written", sum(manifest["written"].values()) > 200, json.dumps(manifest["written"]))

    p = run([py, EXP / "train.py", "--data", T / "data", "--out", T / "run", "--tiny", "--max-steps", "4",
             "--batch-size", "4", "--workers", "0", "--eval-every", "2", "--ckpt-every", "2", "--val-limit", "16"])
    check("train.py --tiny", p.returncode == 0 and (T / "run/best/model.safetensors").exists())
    for v in ("dropin", "auto"):
        p = run([py, EXP / "export_layout.py", "--src", T / "run/best", "--out", T / f"export/6L-{v}", "--variant", v])
        check(f"export_layout {v}", p.returncode == 0)
    # tiny_config caps layers at 2; the release scripts check num_hidden_layers vs --size, so patch a copy for 6L/24L.
    for size in ("6L", "24L"):
        for v in ("dropin", "auto"):
            d = T / f"export/{size}-{v}"
            if size != "6L":
                shutil.copytree(T / f"export/6L-{v}", d, dirs_exist_ok=True)
    p = run([py, EXP / "eval.py", "--data", T / "data", "--ours", T / "export/6L-dropin", "--ours-auto", T / "export/6L-auto",
             "--out", T / "eval/6L"])
    check("eval.py (ours + ours-auto)", p.returncode == 0 and (T / "eval/6L/predictions.parquet").exists())
    fake_audeering(T / "eval/6L", T / "data", T / "eval/24L")
    check("fake audeering rows added to a copy (24L eval dir)", (T / "eval/24L/eval_summary.json").exists())

    p = run([py, HERE / "data_stats.py", "--data", T / "data", "--out", T / "eval/data_stats.json"])
    ds = json.loads((T / "eval/data_stats.json").read_text()) if p.returncode == 0 else {}
    check("data_stats.py", p.returncode == 0 and set(ds.get("cv_by_locale", {})) == {"en", "es", "de", "fr", "ja", "ca"},
          f"locales={sorted(ds.get('cv_by_locale', {}))}")
    check("data_stats licences come from shards (speechocean CC-BY-4.0)",
          ds.get("licences", {}).get("speechocean") == "CC-BY-4.0", str(ds.get("licences")))

    if not a.skip_onnx:
        p = run([py, HERE / "export_onnx.py", T / "export/6L-auto", T / "onnx/6L-auto", "--n", "2"])
        par = json.loads((T / "onnx/6L-auto/parity.json").read_text()) if p.returncode == 0 else {}
        check("export_onnx fp32 parity (max logit diff < 1e-4)",
              p.returncode == 0 and par["fp32"]["max_logit_diff"] < 1e-4, json.dumps(par.get("fp32")))
        check("export_onnx int8 file written + parity reported", p.returncode == 0 and "int8" in par, json.dumps(par.get("int8")))

        # an input-sensitive copy for the browser test (the 4-step tiny model is nearly constant)
        from safetensors.torch import load_file, save_file

        sharp = T / "export/6L-auto-sharp"
        shutil.copytree(T / "export/6L-auto", sharp, dirs_exist_ok=True)
        sd = load_file(str(sharp / "model.safetensors"))
        sd["classifier.weight"] = sd["classifier.weight"] * 300
        sd["projector.weight"] = sd["projector.weight"] * 3
        save_file(sd, str(sharp / "model.safetensors"), metadata={"format": "pt"})
        (sharp / "pytorch_model.bin").unlink()
        p = run([py, HERE / "export_onnx.py", sharp, T / "onnx/6L-auto-sharp", "--n", "2"])
        check("export_onnx on the input-sensitive copy", p.returncode == 0, p.stdout.strip().splitlines()[-1] if p.stdout else "")
        if a.space:
            for dt in ("fp32", "q8"):
                p = run([py, HERE / "test_space.py", "--onnx-dir", T / "onnx/6L-auto-sharp", "--shots", T / f"shots-{dt}",
                         "--dtype", dt])
                print(p.stdout)
                check(f"test_space.py (headless Chromium, {dt})", p.returncode == 0, (p.stdout.strip().splitlines() or [""])[-1])

    # cards
    rc = [py, HERE / "render_cards.py", "--eval", f"24L={T / 'eval/24L'}", "--eval", f"6L={T / 'eval/6L'}",
          "--manifest", T / "data/manifest.json", "--data-stats", T / "eval/data_stats.json",
          "--train", f"6L={T / 'run'}", "--exports", T / "export", "--out", T / "cards"]
    if not a.skip_onnx:
        rc += ["--onnx", f"6L={T / 'onnx/6L-auto'}"]
    p = run(rc)
    print(p.stdout)
    check("render_cards.py renders 4 cards", p.returncode == 0 and len(list((T / "cards").glob("*.md"))) == 4)
    check("6L cards pick up audeering rows from the 24L eval dir", "compared with ['audeering-24L', 'audeering-6L']" in p.stdout
          and p.stdout.count("compared with ['audeering-24L', 'audeering-6L']") == 4)

    from huggingface_hub import ModelCard

    import render_cards as R

    res = R.Results({"24L": T / "eval/24L", "6L": T / "eval/6L"})
    for f in sorted((T / "cards").glob("*.md")):
        text = f.read_text()
        size, variant = f.stem.split("-")
        card = ModelCard(text)
        er = card.data.eval_results or []
        mine = res.group(f"cis-{size}-{variant}", lambda r: True)
        mae_all = [e.metric_value for e in er if e.dataset_name == "Held-out speakers, all sources" and e.metric_type == "mae"]
        check(f"{f.name}: YAML parses, license/base_model/pipeline_tag",
              card.data.license == "apache-2.0" and card.data.base_model == "facebook/wav2vec2-large-robust"
              and card.data.pipeline_tag == "audio-classification")
        check(f"{f.name}: model-index age MAE == recomputed", mae_all and abs(mae_all[0] - round(mine["age_mae"], 2)) < 1e-9,
              f"{mae_all} vs {mine['age_mae']:.4f}")
        check(f"{f.name}: languages/datasets", card.data.language == ["en", "ca", "de", "es", "fr", "ja"]
              and "mispeech/speechocean762" in (card.data.datasets or []), f"{card.data.language} {card.data.datasets}")
        check(f"{f.name}: no placeholders, no 'nan', CC-BY-NC-SA comparison label",
              not re.search(r"\{\{[^}]*\}\}|\bnan\b", text) and "evaluated for comparison only; CC-BY-NC-SA weights, not redistributed" in text)
        check(f"{f.name}: speechocean listed as CC-BY-4.0", "speechocean762" in text and "Apache-2.0 (" not in text
              and re.search(r"speechocean762\]\([^)]*\) \| CC-BY-4.0", text) is not None)
        check(f"{f.name}: per-language rows for all 6 CV locales",
              all(f"(`{l}`)" in text.split("### By language")[1].split("###")[0] for l in ("en", "es", "de", "fr", "ja", "ca")))
        if variant == "auto":
            check(f"{f.name}: pipeline function_to_apply + LocalAI option", 'function_to_apply="none"' in text
                  and f"age_gender_model:{R.repo_id(size, 'auto')}" in text)
            has_onnx = "### ONNX and in-browser use" in text
            check(f"{f.name}: ONNX section only where exported", has_onnx == (size == "6L" and not a.skip_onnx))
        else:
            check(f"{f.name}: post_init snippet", "self.post_init()" in text and "init_weights()" in text)
        check(f"{f.name}: no agent/automation wording", not re.search(r"\b(agent|automated|autonomous|AI-generated)\b", text, re.I))

    # the dropin snippet in the card actually runs against the tiny export
    snippet = (T / "cards/6L-dropin.md").read_text().split("```python\n", 1)[1].split("```", 1)[0]
    snippet = snippet.replace(f'"{R.repo_id("6L", "dropin")}"', repr(str(T / "export/6L-dropin")))
    p = run([py, "-c", snippet])
    check("card drop-in snippet runs (transformers 5)", p.returncode == 0 and "[[" in p.stdout, p.stdout.strip()[-80:])
    blocks = (T / "cards/6L-auto.md").read_text().split("```python\n")
    snip = blocks[1].split("```", 1)[0].replace(f'"{R.repo_id("6L", "auto")}"', repr(str(T / "export/6L-auto")))
    p = run([py, "-c", snip])
    check("card AutoModel snippet runs", p.returncode == 0 and "'age'" in p.stdout, p.stdout.strip()[-120:])
    import soundfile as sf

    sf.write(T / "speech.wav", (0.1 * np.sin(np.arange(24000) / 7.0)).astype(np.float32), 16000)
    snip = blocks[2].split("```", 1)[0].replace(f'"{R.repo_id("6L", "auto")}"', repr(str(T / "export/6L-auto")))
    snip = (f"import soundfile as sf\nwav, _ = sf.read({str(T / 'speech.wav')!r}, dtype='float32')\n" + snip
            + "\nprint(age, probs.tolist())\n")
    snip2 = snip + (f"\nfrom transformers import AutoFeatureExtractor, AutoModelForAudioClassification\nimport soundfile as sf\n"
                    f"m=AutoModelForAudioClassification.from_pretrained({str(T / 'export/6L-auto')!r}).eval()\n"
                    f"fe=AutoFeatureExtractor.from_pretrained({str(T / 'export/6L-auto')!r})\n"
                    f"w,_=sf.read({str(T / 'speech.wav')!r}, dtype='float32')\n"
                    f"l=m(**fe(w, sampling_rate=16000, return_tensors='pt')).logits[0]\n"
                    f"assert abs(float(l[0])*100-age)<1e-3, (float(l[0])*100, age)\n"
                    f"assert torch.allclose(torch.softmax(l[1:4],-1), probs, atol=1e-5)\nprint('PIPE_OK')\n")
    p = run([py, "-c", snip2])
    check("card pipeline snippet == direct AutoModel parse", p.returncode == 0 and "PIPE_OK" in p.stdout, p.stdout.strip()[-120:])

    # publish dry runs
    for size in ("6L", "24L"):
        for v in ("dropin", "auto"):
            cmd = [py, HERE / "publish.py", "--size", size, "--variant", v, "--export", T / f"export/{size}-{v}",
                   "--readme", T / f"cards/{size}-{v}.md"]
            if v == "auto" and size == "6L" and not a.skip_onnx:
                cmd += ["--onnx", T / "onnx/6L-auto"]
            p = run(cmd)
            # tiny exports have 2 layers, so the layer-count guard must refuse them: that is the expected outcome
            check(f"publish dry-run {size}-{v} refuses the 2-layer tiny export (layer guard)",
                  p.returncode != 0 and "num_hidden_layers 2 does not match" in (p.stdout + p.stderr))
    # patch layer counts in copies to see a clean dry run
    for size in ("6L", "24L"):
        for v in ("dropin", "auto"):
            d = T / f"export-patched/{size}-{v}"
            shutil.copytree(T / f"export/{size}-{v}", d, dirs_exist_ok=True)
            cfg = json.loads((d / "config.json").read_text())
            cfg["num_hidden_layers"] = int(size[:-1])
            (d / "config.json").write_text(json.dumps(cfg, indent=2))
            cmd = [py, HERE / "publish.py", "--size", size, "--variant", v, "--export", d, "--readme", T / f"cards/{size}-{v}.md"]
            if v == "auto" and size == "6L" and not a.skip_onnx:
                cmd += ["--onnx", T / "onnx/6L-auto"]
            p = run(cmd)
            files = set(re.findall(r"^\s+(\S+)\s+[\d,.]+ [KMG]?B$", p.stdout, re.M)) - {"total"}
            want = {"config.json", "preprocessor_config.json", "vocab.json", "model.safetensors", "pytorch_model.bin", "README.md"}
            if v == "auto" and size == "6L" and not a.skip_onnx:
                want |= {"onnx/model.onnx", "onnx/model_quantized.onnx"}
            check(f"publish dry-run {size}-{v} stages exactly the allow-list", p.returncode == 0 and set(files) == want
                  and "dry run: nothing uploaded" in p.stdout, str(sorted(set(files) ^ want)))
    p = run([py, HERE / "publish.py", "--size", "6L", "--variant", "auto", "--export", T / "export-patched/6L-dropin",
             "--readme", T / "cards/6L-auto.md"])
    check("publish refuses a dropin export under --variant auto", p.returncode != 0 and "architectures" in (p.stdout + p.stderr))
    p = run([py, HERE / "publish.py", "--size", "6L", "--variant", "dropin", "--export", T / "export-patched/6L-dropin",
             "--readme", T / "cards/24L-dropin.md"])
    check("publish refuses a card rendered for another repo", p.returncode != 0 and "is not titled" in (p.stdout + p.stderr))

    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
