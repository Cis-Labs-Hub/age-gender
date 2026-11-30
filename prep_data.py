"""Colab-side data preparation for the Cis Labs age/gender model (written for Colab, CPU-bound).

Sources (licence recorded on every row):
  vctk         CC-BY-4.0. VCTK 0.92 (Univ. of Edinburgh CSTR), doi:10.7488/ds/2645. Exact ages
               (18-38) + F/M from speaker-info.txt; audio wav48_silence_trimmed/*_mic1.flac.
  speechocean  CC-BY-4.0 (OpenSLR SLR101; the HF mirror card says Apache-2.0). 250 Mandarin-L1 speakers
               reading English, children (6-12) and adults, about half children; columns speaker/gender(m,f)/age.
  libritts_r   CC-BY-4.0. mythicinfinity/libritts_r (HF parquet, 24 kHz). Gender only, from
               LibriSpeech SPEAKERS.TXT (openslr.org/resources/12/raw-metadata.tar.gz, CC-BY-4.0).
  cv           CC0-1.0. Common Voice scripted speech downloaded by a human from the Mozilla Data
               Collective (MDC); pass the extracted locale dirs with --cv-dir. Not used unless given.

Labels per row:
  age_years   float, NaN when unknown; age_mask 1/0. CV brackets -> midpoints (see CV_AGE).
  age_decade  int decade index for decade accuracy (exact ages: floor(age/10); CV: bracket index).
  gender      0 female, 1 male, 2 child, -1 unknown (masked from the CE loss).
              child := known age < 13 (overrides sex). CV has no child bracket ("teens" is <19).
  sex         raw f/m/'' (kept so child rows can still be scored on binary sex later).

Selection: speaker-disjoint train/val/test by salted hash of (source, speaker); a per-speaker
clip cap (separate for train and eval); on train, decade x gender cells are capped with
round-robin over speakers (maximises speakers per cell).

Output (``--out``): ``{split}-{k:05d}.i16`` (concatenated int16 PCM, 16 kHz mono) +
``{split}-{k:05d}.parquet`` (offset, num_samples, labels, source, licence, provenance),
and ``manifest.json`` with counts per source/split/cell and the run arguments.

Examples (Colab):
  python prep_data.py --out /content/data --sources vctk,speechocean,libritts_r
  python prep_data.py --out /content/data --sources cv,vctk,speechocean,libritts_r \
      --cv-dir /content/cv/cv-corpus-27.0-2026-09-11/en --cv-version cv-corpus-27.0-2026-09-11
  python prep_data.py --selftest --out /tmp/agtest       # synthetic data, no downloads
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SR = 16000
CHILD_MAX_AGE = 12  # child := age < 13

VCTK_URL = "https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content"
VCTK_MD5 = "8a6ba2946b36fcbef0212cad601f4bfa"  # VCTK-Corpus-0.92.zip, DSpace checksum
LIBRISPEECH_META_URL = "https://www.openslr.org/resources/12/raw-metadata.tar.gz"

LICENCES = {
    "vctk": "CC-BY-4.0",
    "speechocean": "CC-BY-4.0",  # OpenSLR SLR101 (original release); the HF mirror's card says Apache-2.0
    "libritts_r": "CC-BY-4.0",
    "cv": "CC0-1.0",
    "synthetic": "none",
}
PROVENANCE = {
    "vctk": "VCTK 0.92, doi:10.7488/ds/2645, " + VCTK_URL,
    "speechocean": "speechocean762 (OpenSLR SLR101, CC-BY-4.0) via hf:mispeech/speechocean762 (train+test pooled, re-split by speaker)",
    "libritts_r": "hf:mythicinfinity/libritts_r + LibriSpeech SPEAKERS.TXT (" + LIBRISPEECH_META_URL + ")",
    "cv": "Mozilla Data Collective download (Common Voice scripted speech)",
}

# Common Voice demographics spec (common-voice/common-voice web/src/stores/demographics.ts):
# teens '< 19', twenties '19 - 29', ... nineties '> 89'. Note the 'fourties' spelling.
# 'teens' midpoint 16 assumes 13-18 (no under-13 bracket exists).
CV_AGE = {"teens": (16.0, 1), "twenties": (24.0, 2), "thirties": (34.5, 3), "fourties": (44.5, 4),
          "fifties": (54.5, 5), "sixties": (64.5, 6), "seventies": (74.5, 7), "eighties": (84.5, 8),
          "nineties": (92.0, 9)}
# Current values: male_masculine, female_feminine, intersex, transgender, non-binary,
# do_not_wish_to_say; legacy (<= CV 16): male, female, other. Only the binary voice classes
# are used as gender targets; every other value keeps the clip for age with gender masked.
CV_GENDER = {"male_masculine": "m", "male": "m", "female_feminine": "f", "female": "f"}


@dataclass
class Rec:
    source: str
    speaker: str
    utt_id: str
    ref: tuple  # ("zip", zip_path, member) | ("bytes", b) | ("file", path) | ("array", np, sr)
    age_years: float = float("nan")
    age_decade: int = -1
    age_bin: str = ""
    sex: str = ""
    lang: str = "en"
    split: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def gender(self) -> int:
        if not math.isnan(self.age_years) and self.age_years <= CHILD_MAX_AGE:
            return 2
        return {"f": 0, "m": 1}.get(self.sex, -1)

    @property
    def cell(self) -> tuple:
        return (self.age_decade, self.gender)


def exact_age(rec: Rec, age: float):
    rec.age_years = float(age)
    rec.age_decade = int(age // 10)
    rec.age_bin = str(int(age))


# ----------------------------------------------------------------------------- downloads
def fetch(url: str, dest: Path, md5: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"downloading {url} -> {dest}", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(["wget", "-q", "-c", "-O", str(tmp), url], check=True)
        tmp.rename(dest)
    if md5:
        h = hashlib.md5()
        with open(dest, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != md5:
            raise SystemExit(f"md5 mismatch for {dest}: {h.hexdigest()} != {md5}")
    return dest


# ----------------------------------------------------------------------------- readers
VCTK_HF_MIRROR = "kth-tmh/vctk"  # KTH speech group's copy of VCTK 0.92 (CC-BY-4.0), original flac files, both mics


def read_vctk_hf(raw: Path, limit: int | None) -> list[Rec]:
    """VCTK 0.92 from the Hub mirror, used when DataShare is unreachable (it returns 403 to Colab IPs,
    2026-11-30). Keeps mic1 only, like the zip path; ages/genders are the mirror's speaker-info columns."""
    from datasets import Audio, Dataset, concatenate_datasets
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(VCTK_HF_MIRROR, repo_type="dataset", local_dir=str(raw / "vctk_hf"),
                                   allow_patterns=["parquet/train/*.arrow", "README.md"]))
    ds = concatenate_datasets([Dataset.from_file(str(f)) for f in sorted(local.glob("parquet/train/*.arrow"))])
    ds = ds.cast_column("audio", Audio(decode=False))
    out = raw / "vctk_flac"
    recs = []
    for row in ds:
        name = Path(row["file"]).name
        if not name.endswith("_mic1.flac") or not str(row.get("age") or "").strip().isdigit():
            continue
        sid = row["speaker_id"]
        dst = out / sid / name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(row["audio"]["bytes"])
        r = Rec("vctk", sid, Path(name).stem, ("file", str(dst)), sex={"F": "f", "M": "m"}.get(str(row["gender"]).upper(), ""))
        exact_age(r, int(row["age"]))
        recs.append(r)
        if limit and len(recs) >= limit:
            break
    PROVENANCE["vctk"] = f"VCTK 0.92, doi:10.7488/ds/2645, via hf:{VCTK_HF_MIRROR} (mic1)"
    print(f"vctk (hf mirror): {len(recs)} clips, {len({r.speaker for r in recs})} speakers")
    return recs


def read_vctk(raw: Path, limit: int | None) -> list[Rec]:
    try:
        zpath = fetch(VCTK_URL, raw / "VCTK-Corpus-0.92.zip", md5=VCTK_MD5)
    except Exception as e:  # noqa: BLE001
        print(f"vctk: DataShare download failed ({e}); using the Hub mirror {VCTK_HF_MIRROR}", flush=True)
        return read_vctk_hf(raw, limit)
    recs = []
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        info_name = next(n for n in names if n.endswith("speaker-info.txt"))
        spk = {}
        for i, line in enumerate(z.read(info_name).decode("utf-8", "replace").splitlines()):
            parts = line.split()
            if i == 0 or len(parts) < 3 or not parts[1].isdigit():
                continue
            spk[parts[0]] = (int(parts[1]), parts[2].upper())
        for n in names:
            if "wav48_silence_trimmed/" not in n or not n.endswith("_mic1.flac"):
                continue
            sid = n.split("/")[-2]
            if sid not in spk:
                continue
            age, g = spk[sid]
            r = Rec("vctk", sid, Path(n).stem, ("zip", str(zpath), n), sex={"F": "f", "M": "m"}.get(g, ""))
            exact_age(r, age)
            recs.append(r)
            if limit and len(recs) >= limit:
                break
    print(f"vctk: {len(recs)} clips, {len({r.speaker for r in recs})} speakers")
    return recs


def read_speechocean(limit: int | None) -> list[Rec]:
    from datasets import Audio, load_dataset

    recs = []
    for split in ("train", "test"):
        ds = load_dataset("mispeech/speechocean762", split=split)
        ds = ds.cast_column("audio", Audio(decode=False))
        for i, row in enumerate(ds):
            r = Rec("speechocean", str(row["speaker"]), f"{split}-{i:05d}", ("bytes", row["audio"]["bytes"]),
                    sex={"f": "f", "m": "m"}.get(str(row["gender"]).lower(), ""), lang="en-L2zh")
            exact_age(r, row["age"])
            recs.append(r)
            if limit and len(recs) >= limit:
                break
    n_child = len({r.speaker for r in recs if r.gender == 2})
    print(f"speechocean: {len(recs)} clips, {len({r.speaker for r in recs})} speakers ({n_child} children)")
    return recs


def librispeech_sex(raw: Path) -> dict[str, str]:
    tgz = fetch(LIBRISPEECH_META_URL, raw / "librispeech-raw-metadata.tar.gz")
    with tarfile.open(tgz) as t:
        member = next(m for m in t.getmembers() if m.name.endswith("SPEAKERS.TXT"))
        text = t.extractfile(member).read().decode("utf-8", "replace")
    out = {}
    for line in text.splitlines():
        if line.startswith(";") or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if parts[1] in ("F", "M"):
            out[parts[0]] = parts[1].lower()
    return out


def read_cv(cv_dirs: list[str], limit: int | None, min_votes: int = 2) -> list[Rec]:
    csv.field_size_limit(sys.maxsize)
    recs = []
    for d in map(Path, cv_dirs):
        durs = {}
        if (d / "clip_durations.tsv").exists():
            with open(d / "clip_durations.tsv", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    durs[row["clip"]] = float(row["duration[ms]"]) / 1000.0
        locale = d.name
        with open(d / "validated.tsv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                age_s, gen_s = (row.get("age") or "").strip(), (row.get("gender") or "").strip()
                sex = CV_GENDER.get(gen_s, "")
                if age_s not in CV_AGE and not sex:
                    continue
                if int(row.get("up_votes") or 0) < min_votes:
                    continue
                r = Rec("cv", row["client_id"], row["path"], ("file", str(d / "clips" / row["path"])),
                        sex=sex, lang=row.get("locale") or locale, extra={"cv_gender": gen_s})
                if age_s in CV_AGE:
                    r.age_years, r.age_decade = CV_AGE[age_s]
                    r.age_bin = age_s
                if row["path"] in durs:
                    r.extra["dur"] = durs[row["path"]]
                recs.append(r)
                if limit and len(recs) >= limit:
                    break
    print(f"cv: {len(recs)} labelled clips, {len({r.speaker for r in recs})} speakers")
    return recs


# ----------------------------------------------------------------------------- selection
def speaker_split(source: str, speaker: str, salt: str, val: float, test: float) -> str:
    h = int(hashlib.sha1(f"{salt}:{source}:{speaker}".encode()).hexdigest()[:12], 16) / float(1 << 48)
    return "test" if h < test else ("val" if h < test + val else "train")


def assign_splits(recs: list[Rec], fracs: dict, salt: str):
    for r in recs:
        val, test = fracs.get(r.source, fracs["default"])
        r.split = speaker_split(r.source, r.speaker, salt, val, test)


def select(recs: list[Rec], train_cap: int, eval_cap: int, cell_cap: int, seed: int,
           min_s: float) -> list[Rec]:
    rng = random.Random(seed)
    recs = [r for r in recs if r.extra.get("dur", 1e9) >= min_s]
    by_spk = defaultdict(list)
    for r in recs:
        by_spk[(r.source, r.speaker, r.split)].append(r)
    capped = {}
    for k, lst in by_spk.items():
        rng.shuffle(lst)
        capped[k] = lst[: (train_cap if k[2] == "train" else eval_cap)]
    out = [r for k, lst in capped.items() if k[2] != "train" for r in lst]
    # train: round-robin over speakers within each decade x gender cell
    cells = defaultdict(lambda: defaultdict(list))
    for k, lst in capped.items():
        if k[2] != "train":
            continue
        for r in lst:
            cells[r.cell][k].append(r)
    for cell, spk in cells.items():
        keys = list(spk)
        rng.shuffle(keys)
        taken, depth = [], 0
        while len(taken) < cell_cap and keys:
            nxt = []
            for k in keys:
                if depth < len(spk[k]):
                    taken.append(spk[k][depth])
                    nxt.append(k)
                    if len(taken) >= cell_cap:
                        break
            keys, depth = nxt, depth + 1
        out.extend(taken)
    return out


# ----------------------------------------------------------------------------- audio
_ZIPS: dict = {}


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    from scipy.signal import resample_poly

    g = math.gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def _decode_bytes(b: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf

    try:
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
        return x.mean(axis=1), sr
    except Exception:  # mp3 on an old libsndfile, etc.: fall back to ffmpeg
        p = subprocess.run(["ffmpeg", "-v", "quiet", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le",
                            "pipe:1"], input=b, capture_output=True, check=True)
        return np.frombuffer(p.stdout, dtype=np.float32).copy(), SR


def load_audio(ref: tuple) -> np.ndarray:
    kind = ref[0]
    if kind == "array":
        x, sr = ref[1], ref[2]
    elif kind == "zip":
        z = _ZIPS.get(ref[1]) or _ZIPS.setdefault(ref[1], zipfile.ZipFile(ref[1]))
        x, sr = _decode_bytes(z.read(ref[2]))
    elif kind == "bytes":
        x, sr = _decode_bytes(ref[1])
    elif kind == "file":
        x, sr = _decode_bytes(Path(ref[1]).read_bytes())
    else:
        raise ValueError(kind)
    return _resample(np.asarray(x, dtype=np.float32), sr)


def _work(args):
    rec, max_s, min_s = args
    try:
        x = load_audio(rec.ref)
    except Exception as e:  # noqa: BLE001
        return rec, None, f"{type(e).__name__}: {e}"
    if len(x) < min_s * SR:
        return rec, None, "too_short"
    if len(x) > max_s * SR:  # keep the centre: CV/LibriTTS clips have leading/trailing silence
        s = (len(x) - int(max_s * SR)) // 2
        x = x[s: s + int(max_s * SR)]
    peak = float(np.abs(x).max()) or 1.0
    scale = 1.0 if peak <= 1.0 else 1.0 / peak
    return rec, (np.clip(x * scale, -1, 1) * 32767).astype(np.int16), None


class ShardWriter:
    def __init__(self, out: Path, split: str, shard_samples: int):
        self.out, self.split, self.limit = out, split, shard_samples
        self.k, self.f, self.rows, self.pos = -1, None, [], 0
        self.n = 0
        self._open()

    def _open(self):
        self.close()
        self.k += 1
        self.f = open(self.out / f"{self.split}-{self.k:05d}.i16", "wb")
        self.rows, self.pos = [], 0

    def add(self, rec: Rec, pcm: np.ndarray):
        if self.pos + len(pcm) > self.limit and self.rows:
            self._open()
        self.f.write(pcm.tobytes())
        self.rows.append({
            "id": f"{rec.source}/{rec.utt_id}", "source": rec.source, "licence": LICENCES[rec.source],
            "provenance": PROVENANCE.get(rec.source, ""), "speaker": f"{rec.source}:{rec.speaker}",
            "split": rec.split, "offset": self.pos, "num_samples": len(pcm),
            "age_years": rec.age_years, "age_mask": int(not math.isnan(rec.age_years)),
            "age_decade": rec.age_decade, "age_bin": rec.age_bin, "gender": rec.gender, "sex": rec.sex,
            "lang": rec.lang, "cv_gender": rec.extra.get("cv_gender", ""),
        })
        self.pos += len(pcm)
        self.n += 1

    def close(self):
        if self.f is None:
            return
        self.f.close()
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self.rows:
            pq.write_table(pa.Table.from_pylist(self.rows), self.out / f"{self.split}-{self.k:05d}.parquet")
        else:
            os.remove(self.out / f"{self.split}-{self.k:05d}.i16")
        self.f = None


def write_all(recs: list[Rec], writers: dict, args, stats: Counter):
    jobs = ((r, args.max_seconds, args.min_seconds) for r in recs)
    with Pool(args.workers) as pool:
        for i, (rec, pcm, err) in enumerate(pool.imap_unordered(_work, jobs, chunksize=16)):
            if err:
                stats[f"drop:{rec.source}:{err.split(':')[0]}"] += 1
                continue
            writers[rec.split].add(rec, pcm)
            stats[f"{rec.source}:{rec.split}"] += 1
            if i % 5000 == 0:
                print(f"  wrote {i}/{len(recs)}", flush=True)


def stream_libritts(writers: dict, args, sex_map: dict, stats: Counter, fracs: dict):
    """LibriTTS-R is streamed (gender only): per-speaker cap applied on the fly."""
    from datasets import Audio, load_dataset

    per_spk = Counter()
    n = 0
    for sub in args.libritts_subsets.split(","):
        ds = load_dataset("mythicinfinity/libritts_r", "clean" if "clean" in sub else "other", split=sub,
                          streaming=True).cast_column("audio", Audio(decode=False))
        for row in ds:
            spk = str(row["speaker_id"])
            sex = sex_map.get(spk, "")
            if not sex:
                continue
            split = speaker_split("libritts_r", spk, args.salt, *fracs.get("libritts_r", fracs["default"]))
            cap = args.train_per_speaker if split == "train" else args.eval_per_speaker
            cap = min(cap, args.libritts_per_speaker)
            if per_spk[spk] >= cap:
                continue
            rec = Rec("libritts_r", spk, row["id"], ("bytes", row["audio"]["bytes"]), sex=sex, split=split)
            rec, pcm, err = _work((rec, args.max_seconds, args.min_seconds))
            if err:
                stats[f"drop:libritts_r:{err.split(':')[0]}"] += 1
                continue
            per_spk[spk] += 1
            writers[split].add(rec, pcm)
            stats[f"libritts_r:{split}"] += 1
            n += 1
            if args.limit and n >= args.limit:
                return
    print(f"libritts_r: {n} clips, {len(per_spk)} speakers")


def synthetic(n_spk=40, per=6) -> list[Rec]:
    rng = np.random.default_rng(0)
    recs = []
    for s in range(n_spk):
        age = float(rng.integers(6, 80))
        sex = "f" if s % 2 else "m"
        for u in range(per):
            t = np.arange(int(SR * rng.uniform(1.5, 12))) / SR
            x = (0.3 * np.sin(2 * np.pi * (100 + 3 * s) * t)).astype(np.float32)
            r = Rec("synthetic", f"s{s:03d}", f"s{s:03d}_{u}", ("array", x, SR), sex=sex)
            exact_age(r, age)
            recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw", type=Path, default=Path("/content/raw"))
    ap.add_argument("--sources", default="vctk,speechocean,libritts_r")
    ap.add_argument("--cv-dir", action="append", default=[], help="extracted CV locale dir (repeatable)")
    ap.add_argument("--cv-version", default="")
    ap.add_argument("--libritts-subsets", default="train.clean.100,train.clean.360,dev.clean,test.clean")
    ap.add_argument("--libritts-per-speaker", type=int, default=12)
    ap.add_argument("--train-per-speaker", type=int, default=30)
    ap.add_argument("--eval-per-speaker", type=int, default=8)
    ap.add_argument("--cell-cap", type=int, default=12000, help="max train clips per decade x gender cell")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--salt", default="cis-age-gender-v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--min-seconds", type=float, default=1.0)
    ap.add_argument("--shard-gb", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=None, help="max clips per source (smoke test)")
    ap.add_argument("--selftest", action="store_true", help="synthetic tones only, no downloads")
    args = ap.parse_args()

    # small corpora get larger eval fractions so there are enough held-out speakers
    fracs = {"default": (args.val_frac, args.test_frac), "speechocean": (0.10, 0.25), "vctk": (0.10, 0.20),
             "synthetic": (0.15, 0.25)}
    args.out.mkdir(parents=True, exist_ok=True)
    shard_samples = int(args.shard_gb * (1 << 30) / 2)
    writers = {s: ShardWriter(args.out, s, shard_samples) for s in ("train", "val", "test")}
    stats: Counter = Counter()
    sources = ["synthetic"] if args.selftest else [s.strip() for s in args.sources.split(",") if s.strip()]
    if "cv" in sources and not args.cv_dir:
        raise SystemExit("--sources cv needs --cv-dir (MDC download)")
    if "cv" in sources:
        PROVENANCE["cv"] += f" {args.cv_version} locales={[Path(d).name for d in args.cv_dir]}"

    indexed: list[Rec] = []
    if "synthetic" in sources:
        indexed += synthetic()
    if "vctk" in sources:
        indexed += read_vctk(args.raw, args.limit)
    if "speechocean" in sources:
        indexed += read_speechocean(args.limit)
    if "cv" in sources:
        indexed += read_cv(args.cv_dir, args.limit)
    assign_splits(indexed, fracs, args.salt)
    chosen = select(indexed, args.train_per_speaker, args.eval_per_speaker, args.cell_cap, args.seed,
                    args.min_seconds)
    print(f"selected {len(chosen)} / {len(indexed)} indexed clips")
    cell_counts = Counter(f"{r.split}|{r.source}|dec{r.age_decade}|g{r.gender}" for r in chosen)
    write_all(chosen, writers, args, stats)
    if "libritts_r" in sources:
        stream_libritts(writers, args, librispeech_sex(args.raw), stats, fracs)
    for w in writers.values():
        w.close()

    # speaker-disjointness check over everything written
    import pyarrow.parquet as pq

    spk = defaultdict(set)
    for p in sorted(args.out.glob("*.parquet")):
        t = pq.read_table(p, columns=["speaker", "split"]).to_pydict()
        for s, sp in zip(t["speaker"], t["split"]):
            spk[sp].add(s)
    overlap = (spk["train"] & spk["val"]) | (spk["train"] & spk["test"]) | (spk["val"] & spk["test"])
    assert not overlap, f"speaker leak across splits: {sorted(overlap)[:5]}"
    manifest = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "licences": {s: LICENCES[s] for s in sources}, "provenance": {s: PROVENANCE.get(s, "") for s in sources},
        "written": dict(sorted(stats.items())), "speakers": {k: len(v) for k, v in spk.items()},
        "selected_cells": dict(sorted(cell_counts.items())), "split_fracs": fracs,
        "label_spec": {"gender": {0: "female", 1: "male", 2: "child", -1: "unknown"},
                       "child_rule": f"age <= {CHILD_MAX_AGE}", "cv_age_midpoints": CV_AGE,
                       "cv_gender_map": CV_GENDER},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps({"written": manifest["written"], "speakers": manifest["speakers"]}, indent=2))


if __name__ == "__main__":
    main()
