"""Publish one age/gender model repo to the Cis-Labs HF org from this machine (VMs never get the token).

Inputs, all downloaded from the VM first:
  --export DIR   export_layout.py output for this size/variant (config.json, preprocessor_config.json, vocab.json,
                 model.safetensors, pytorch_model.bin)
  --readme PATH  rendered card from render_cards.py (e.g. rendered/24L-dropin.md)
  --onnx DIR     optional, auto variant only: export_onnx.py output (its onnx/model.onnx, onnx/model_quantized.onnx)
The repo id comes from repos.py (--size/--variant). Only an allow-list of files is staged (hard links, no copies of
the weights), so eval outputs (predictions.parquet holds Common Voice clip ids) can never be uploaded by accident.

Default is a dry run that prints the staged files and sizes; --check-remote adds a read-only diff against the Hub
(git blob sha1 for small files, LFS sha256 for weights). --upload publishes (create_repo exist_ok + upload_folder)
and, with --collection, adds the repo to the Cis-Labs collection. Auth is the cached `hf auth login`.

  python publish.py --size 24L --variant dropin --export ../artifacts/export/24L-dropin --readme rendered/24L-dropin.md
  python publish.py ... --check-remote
  python publish.py ... --upload [--collection]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from repos import COLLECTION_DESC, COLLECTION_TITLE, ORG, PUBLISHED, SIZES, VARIANTS, repo_id  # noqa: E402

MODEL_FILES = ["config.json", "preprocessor_config.json", "vocab.json", "model.safetensors", "pytorch_model.bin"]
ONNX_FILES = ["model.onnx", "model_quantized.onnx"]
HEADS = {"dropin": ("age.", "gender."), "auto": ("projector.", "classifier.")}


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1000.0
    return str(n)


def validate(size: str, variant: str, export: Path, readme: Path, onnx: Path | None) -> list[str]:
    """Refuse anything that would publish a wrong or inconsistent repo."""
    errs = []
    for f in MODEL_FILES:
        if not (export / f).is_file():
            errs.append(f"missing {export / f}")
    if errs:
        return errs
    cfg = json.loads((export / "config.json").read_text())
    want_arch = "AgeGenderModel" if variant == "dropin" else "Wav2Vec2ForSequenceClassification"
    if cfg.get("architectures") != [want_arch]:
        errs.append(f"config architectures {cfg.get('architectures')} != [{want_arch}] (wrong --variant or export?)")
    want_labels = ["female", "male", "child"] if variant == "dropin" else ["age", "female", "male", "child"]
    labels = [cfg.get("id2label", {}).get(str(i)) for i in range(len(cfg.get("id2label", {})))]
    if labels != want_labels:
        errs.append(f"id2label {labels} != {want_labels}")
    if cfg.get("num_hidden_layers") != int(size[:-1]):
        errs.append(f"num_hidden_layers {cfg.get('num_hidden_layers')} does not match --size {size}")
    with safe_open(str(export / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
    other = HEADS["auto" if variant == "dropin" else "dropin"]
    if not all(any(k.startswith(h) for k in keys) for h in HEADS[variant]):
        errs.append(f"model.safetensors lacks the {variant} heads {HEADS[variant]}")
    if any(k.startswith(other) for k in keys):
        errs.append(f"model.safetensors also holds {other} tensors (that is the 'dual' layout, not {variant})")
    text = readme.read_text() if readme.is_file() else ""
    if not text:
        errs.append(f"missing or empty card {readme}")
    elif re.search(r"\{\{[^}]*\}\}", text):
        errs.append(f"{readme} still has template placeholders")
    elif f"\n# {repo_id(size, variant).split('/')[1]}\n" not in text:
        errs.append(f"{readme} is not titled '# {repo_id(size, variant).split('/')[1]}' (card rendered for another repo?)")
    if text and not text.startswith("---\nlicense: apache-2.0"):
        errs.append(f"{readme}: front matter must start with license: apache-2.0")
    if onnx is not None:
        if variant != "auto":
            errs.append("--onnx only applies to the auto variant")
        for f in ONNX_FILES:
            if not (onnx / "onnx" / f).is_file():
                errs.append(f"missing {onnx / 'onnx' / f}")
    return errs


def stage(export: Path, readme: Path, onnx: Path | None, dest: Path) -> list[tuple[str, Path]]:
    """Hard-link the allow-listed files into dest (copy if linking fails). Returns [(repo path, local path)]."""
    plan = [(f, export / f) for f in MODEL_FILES] + [("README.md", readme)]
    if onnx is not None:
        plan += [(f"onnx/{f}", onnx / "onnx" / f) for f in ONNX_FILES]
    for rel, src in plan:
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return plan


def git_blob_sha1(p: Path) -> str:
    h = hashlib.sha1()
    h.update(f"blob {p.stat().st_size}\0".encode())
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_diff(api, rid: str, plan: list[tuple[str, Path]]):
    if not api.repo_exists(rid):
        print(f"remote: {rid} does not exist yet; every file is new")
        return
    from huggingface_hub.hf_api import RepoFile

    remote = {e.path: e for e in api.list_repo_tree(rid, recursive=True) if isinstance(e, RepoFile)}
    local = {rel for rel, _ in plan}
    for rel, p in plan:
        e = remote.get(rel)
        if e is None:
            state = "new"
        elif getattr(e, "lfs", None):
            state = "unchanged" if e.lfs.sha256 == sha256(p) else "changed"
        else:
            state = "unchanged" if e.blob_id == git_blob_sha1(p) else "changed"
        print(f"  {state:9s} {rel}")
    for rel in sorted(set(remote) - local):
        print(f"  remote-only (kept) {rel}")


def find_collection(api):
    for c in api.list_collections(owner=ORG, limit=100):
        if c.title == COLLECTION_TITLE:
            return api.get_collection(c.slug)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=SIZES, required=True)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--readme", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--check-remote", action="store_true", help="read-only diff against the Hub")
    ap.add_argument("--upload", action="store_true", help="actually publish (default: dry run)")
    ap.add_argument("--collection", action="store_true", help=f"with --upload: add to the '{COLLECTION_TITLE}' collection")
    ap.add_argument("--message", default="Release v1")
    a = ap.parse_args()

    rid = repo_id(a.size, a.variant)
    errs = validate(a.size, a.variant, a.export, a.readme, a.onnx)
    if errs:
        raise SystemExit("refusing to publish:\n  " + "\n  ".join(errs))
    with tempfile.TemporaryDirectory(prefix="cis-ag-stage-") as tmp:
        dest = Path(tmp)
        plan = stage(a.export, a.readme, a.onnx, dest)
        total = 0
        print(f"[{a.size} {a.variant}] -> {rid}")
        for rel, p in plan:
            n = (dest / rel).stat().st_size
            total += n
            print(f"  {rel:28s} {human(n):>10s}")
        print(f"  {'total':28s} {human(total):>10s}")
        api = None
        if a.check_remote or a.upload:
            from huggingface_hub import HfApi

            api = HfApi()
        if a.check_remote:
            remote_diff(api, rid, plan)
        if not a.upload:
            print("dry run: nothing uploaded (pass --upload to publish)")
            return
        if (a.size, a.variant) not in PUBLISHED:
            raise SystemExit(f"{rid} is not in repos.PUBLISHED (one public model per task + dataset); not uploading")
        api.create_repo(rid, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(dest), repo_id=rid, repo_type="model", commit_message=a.message)
        print("published", f"https://huggingface.co/{rid}")
        if a.collection:
            col = find_collection(api) or api.create_collection(namespace=ORG, title=COLLECTION_TITLE,
                                                                description=COLLECTION_DESC, exists_ok=True)
            if rid not in {i.item_id for i in (col.items or [])}:
                api.add_collection_item(col.slug, item_id=rid, item_type="model", exists_ok=True)
            print("collection", col.slug)


if __name__ == "__main__":
    main()
