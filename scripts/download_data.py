"""Download the chest X-ray (NORMAL vs PNEUMONIA) dataset with ground-truth labels.

Source dataset: Roboflow Universe "Chest X-Rays" (CC BY 4.0)
    https://universe.roboflow.com/mohamed-traore-2ekkp/chest-x-rays-qjmia/dataset/2

Two download back-ends produce the same ImageFolder layout (data/{train,val,test}/<class>/*.jpg):

* ``--source huggingface`` (default, no account needed): the official Roboflow export
  mirrored on Hugging Face (keremberke/chest-xray-classification).
* ``--source roboflow``: the Roboflow API, works for *any* Universe classification project.
  Needs a free API key (https://app.roboflow.com -> Settings -> API keys):

      export ROBOFLOW_API_KEY=xxxx
      python scripts/download_data.py --source roboflow \\
          --workspace mohamed-traore-2ekkp --project chest-x-rays-qjmia --version 2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HF_BASE = "https://huggingface.co/datasets/keremberke/chest-xray-classification/resolve/main/data"
HF_SPLITS = {"train": "train.zip", "val": "valid.zip", "test": "test.zip"}
ROBOFLOW_API = "https://api.roboflow.com"
SPLIT_RENAMES = {"valid": "val", "validation": "val"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download(url: str, dest: Path) -> None:
    print(f"  downloading {url.split('?')[0]}")
    request = urllib.request.Request(url, headers={"User-Agent": "cnn-image-classification/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as f:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def safe_extract(archive: Path, target: Path) -> None:
    """Extract a zip while refusing entries that would escape `target` (zip-slip)."""
    target = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            dest = (target / member.filename).resolve()
            if target != dest and target not in dest.parents:
                raise RuntimeError(f"Unsafe path in archive: {member.filename}")
        zf.extractall(target)


def from_huggingface(out_dir: Path, tmp: Path) -> None:
    for split, filename in HF_SPLITS.items():
        archive = tmp / filename
        download(f"{HF_BASE}/{filename}", archive)
        safe_extract(archive, out_dir / split)


def from_roboflow(out_dir: Path, tmp: Path, workspace: str, project: str, version: int,
                  api_key: str) -> None:
    query = urllib.parse.urlencode({"api_key": api_key})
    url = f"{ROBOFLOW_API}/{workspace}/{project}/{version}/folder?{query}"
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.load(response)
    link = payload.get("export", {}).get("link")
    if not link:
        raise RuntimeError(f"Roboflow did not return an export link: {payload}")
    archive = tmp / "roboflow.zip"
    download(link, archive)
    extracted = tmp / "roboflow"
    safe_extract(archive, extracted)
    for child in extracted.iterdir():
        if child.is_dir():
            split = SPLIT_RENAMES.get(child.name, child.name)
            if split in HF_SPLITS:
                shutil.move(str(child), out_dir / split)


def summarize(out_dir: Path) -> dict:
    summary = {}
    for split_dir in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        summary[split_dir.name] = {
            cls.name: sum(1 for f in cls.iterdir() if f.suffix.lower() in IMAGE_EXTS)
            for cls in sorted(p for p in split_dir.iterdir() if p.is_dir())
        }
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=("huggingface", "roboflow"), default="huggingface")
    p.add_argument("--out", default="data")
    p.add_argument("--workspace", default="mohamed-traore-2ekkp")
    p.add_argument("--project", default="chest-x-rays-qjmia")
    p.add_argument("--version", type=int, default=2)
    p.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY"))
    p.add_argument("--force", action="store_true", help="overwrite existing split folders")
    args = p.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = [s for s in HF_SPLITS if (out_dir / s).exists() and any((out_dir / s).iterdir())]
    if existing and not args.force:
        sys.exit(f"{out_dir} already contains {existing}; use --force to re-download.")
    for split in HF_SPLITS:
        shutil.rmtree(out_dir / split, ignore_errors=True)

    with tempfile.TemporaryDirectory() as tmp:
        if args.source == "roboflow":
            if not args.api_key:
                sys.exit("Roboflow needs an API key: pass --api-key or set ROBOFLOW_API_KEY.")
            from_roboflow(out_dir, Path(tmp), args.workspace, args.project, args.version, args.api_key)
        else:
            from_huggingface(out_dir, Path(tmp))

    print(json.dumps(summarize(out_dir), indent=2))


if __name__ == "__main__":
    main()
