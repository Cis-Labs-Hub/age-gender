"""Stream one Common Voice locale archive from its MDC presigned URL and keep only the clips we can use.

Runs on the Colab VM. The VM never sees the MDC API key, only a short-lived presigned URL for one archive
(written by tools/mdc_url.py on the Mac and pushed into --url-json). The archive is never stored:
HTTP (resumable Range reads) -> gzip -> tar stream. CV archives list README.md and the TSVs before
clips/, so selection happens mid-stream and the matching clips are written as they pass. If any clip
streams by before validated.tsv has been read, a second pass picks up the missing clips.

Kept clips: validated, >= --min-votes up-votes, a usable age bracket or binary gender (prep_data's
CV_AGE / CV_GENDER), duration within [--min-s, --max-s], at most --per-speaker per client_id (chosen by
a salted hash, so reruns pick the same clips). prep_data.py applies the final train/eval caps.

Output: OUT/<locale>/{validated.tsv, clip_durations.tsv, clips/*.mp3, fetch_stats.json}. The written
validated.tsv holds only the kept rows, so `prep_data.py --cv-dir OUT/<locale>` reads it as usual.
The sha256 of the streamed archive is checked against MDC's checksum.

  python cv_fetch.py --url-json /content/mdc/en.json --out /content/cv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_data import CV_AGE, CV_GENDER  # noqa: E402


class ResumableHTTP(io.RawIOBase):
    """Read-only stream over a URL that reconnects with a Range header after a dropped connection."""

    def __init__(self, url: str, size: int, retries: int = 20):
        self.url, self.size, self.pos, self.retries = url, size, 0, retries
        self.sha = hashlib.sha256()
        self.resp = None
        self.t0 = self.tlast = time.time()
        self.reconnects = 0

    def _open(self):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-"} if self.pos else {})
        self.resp = urllib.request.urlopen(req, timeout=120)

    def readable(self):
        return True

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        for attempt in range(self.retries):
            try:
                if self.resp is None:
                    self._open()
                n = self.resp.readinto(b)
                if n == 0 and self.pos < self.size:
                    raise IOError(f"early EOF at {self.pos}/{self.size}")
                self.sha.update(memoryview(b)[:n])
                self.pos += n
                now = time.time()
                if now - self.tlast > 60:
                    mbps = self.pos / (now - self.t0) / 1e6
                    print(f"  [{self.pos / 1e9:.1f}/{self.size / 1e9:.1f} GB, {mbps:.0f} MB/s avg]", flush=True)
                    self.tlast = now
                return n
            except Exception as e:  # noqa: BLE001
                self.resp = None
                self.reconnects += 1
                print(f"  reconnect {attempt + 1} at {self.pos}: {e}", flush=True)
                time.sleep(min(60, 2 ** attempt))
        raise IOError(f"gave up after {self.retries} retries at {self.pos}")


def select(validated: bytes, durs: dict[str, float], args) -> tuple[dict[str, list[str]], list[str], dict]:
    csv.field_size_limit(sys.maxsize)
    rd = csv.DictReader(io.StringIO(validated.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE)
    header = rd.fieldnames
    by_spk: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    n = {"rows": 0, "labelled": 0, "votes": 0, "duration": 0}
    for row in rd:
        n["rows"] += 1
        age_s, gen_s = (row.get("age") or "").strip(), (row.get("gender") or "").strip()
        if age_s not in CV_AGE and not CV_GENDER.get(gen_s, ""):
            continue
        n["labelled"] += 1
        if int(row.get("up_votes") or 0) < args.min_votes:
            continue
        n["votes"] += 1
        d = durs.get(row["path"])
        if d is None or not (args.min_s <= d <= args.max_s):
            continue
        n["duration"] += 1
        key = hashlib.sha1((args.salt + row["path"]).encode()).hexdigest()
        by_spk[row["client_id"]].append((key, row))
    keep: dict[str, list[str]] = {}
    for spk, rows in by_spk.items():
        rows.sort(key=lambda kr: kr[0])
        keep[spk] = [r["path"] for _, r in rows[: args.per_speaker]]
    kept_rows = [r for rows in by_spk.values() for _, r in sorted(rows, key=lambda kr: kr[0])[: args.per_speaker]]
    n["kept_clips"] = len(kept_rows)
    n["kept_speakers"] = len(keep)
    n["kept_age_speakers"] = len({r["client_id"] for r in kept_rows if (r.get("age") or "").strip() in CV_AGE})
    return keep, header, {"stats": n, "rows": kept_rows}


def stream_pass(url, size, outdir: Path, want: set[str] | None, state: dict, args) -> dict:
    """One pass over the archive. want=None: selection not done yet (it happens when the TSVs pass)."""
    raw = ResumableHTTP(url, size)
    buf = io.BufferedReader(raw, buffer_size=8 << 20)
    clipdir = outdir / "clips"
    clipdir.mkdir(parents=True, exist_ok=True)
    early, wrote = 0, 0
    with tarfile.open(fileobj=buf, mode="r|gz", bufsize=4 << 20) as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            name = parts[-1]
            if len(parts) >= 2 and parts[-2] == "clips":
                if want is None:
                    early += 1
                    continue
                if name in want and not (clipdir / name).exists():
                    data = tf.extractfile(m).read()
                    (clipdir / name).write_bytes(data)
                    wrote += 1
                    if wrote % 20000 == 0:
                        print(f"  wrote {wrote} clips", flush=True)
                continue
            if name in ("clip_durations.tsv", "validated.tsv") and want is None:
                state[name] = tf.extractfile(m).read()
                print(f"  read {m.name} ({len(state[name]) / 1e6:.0f} MB)", flush=True)
                if "clip_durations.tsv" in state and "validated.tsv" in state:
                    durs = {}
                    for line in state["clip_durations.tsv"].decode("utf-8").splitlines()[1:]:
                        c, ms = line.split("\t")[:2]
                        durs[c] = float(ms) / 1000.0
                    keep, header, sel = select(state["validated.tsv"], durs, args)
                    state.update(keep=keep, header=header, sel=sel, durs=durs)
                    want = {p for ps in keep.values() for p in ps}
                    print(f"  selection: {json.dumps(sel['stats'])}; {early} clips streamed past before it", flush=True)
                continue
    ok = raw.pos == size
    digest = raw.sha.hexdigest()
    return {"early": early, "wrote": wrote, "complete": ok, "sha256": digest, "reconnects": raw.reconnects,
            "seconds": round(time.time() - raw.t0), "want": want}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url-json", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-speaker", type=int, default=40)
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--min-s", type=float, default=1.0)
    ap.add_argument("--max-s", type=float, default=10.0)
    ap.add_argument("--salt", default="cis-age-gender-v1")
    args = ap.parse_args()
    meta = json.loads(args.url_json.read_text())
    url, size, checksum = meta["downloadUrl"], int(meta["sizeBytes"]), meta.get("checksum")
    state: dict = {}
    tmp = args.out / ("_" + args.url_json.stem)
    t0 = time.time()
    r1 = stream_pass(url, size, tmp, None, state, args)
    if "keep" not in state:
        raise SystemExit("validated.tsv / clip_durations.tsv not found in archive")
    if checksum and r1["complete"] and r1["sha256"] != checksum:
        raise SystemExit(f"sha256 mismatch: got {r1['sha256']} expected {checksum}")
    passes = [{k: v for k, v in r1.items() if k != "want"}]
    want = r1["want"]
    missing = {p for p in want if not (tmp / "clips" / p).exists()}
    if missing:
        print(f"second pass for {len(missing)} clips that streamed by before selection", flush=True)
        r2 = stream_pass(url, size, tmp, missing, state, args)
        passes.append({k: v for k, v in r2.items() if k != "want"})
        missing = {p for p in want if not (tmp / "clips" / p).exists()}
    # locale dir name from the archive's kept rows (CV 'locale' column), fallback to the json stem
    rows = state["sel"]["rows"]
    locale = (rows[0].get("locale") if rows else None) or args.url_json.stem
    final = args.out / locale
    if final.exists():
        raise SystemExit(f"{final} exists; refusing to overwrite")
    rows = [r for r in rows if r["path"] not in missing]
    with open(tmp / "validated.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=state["header"], delimiter="\t", quoting=csv.QUOTE_NONE,
                           escapechar="\\", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (v or "").replace("\t", " ").replace("\n", " ") for k, v in r.items() if k in state["header"]})
    with open(tmp / "clip_durations.tsv", "w", encoding="utf-8") as f:
        f.write("clip\tduration[ms]\n")
        for r in rows:
            f.write(f"{r['path']}\t{int(round(state['durs'][r['path']] * 1000))}\n")
    stats = {"locale": locale, "archive": meta.get("filename"), "archive_bytes": size, "mdc_checksum": checksum,
             "selection": state["sel"]["stats"], "missing_after_passes": len(missing), "passes": passes,
             "params": {k: v for k, v in vars(args).items() if k not in ("url_json", "out")},
             "seconds": round(time.time() - t0)}
    (tmp / "fetch_stats.json").write_text(json.dumps(stats, indent=2))
    tmp.rename(final)
    print("CV_FETCH_DONE " + json.dumps({k: stats[k] for k in ("locale", "selection", "missing_after_passes", "seconds")}),
          flush=True)


if __name__ == "__main__":
    main()
