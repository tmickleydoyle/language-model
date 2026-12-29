#!/usr/bin/env python3
"""Fetch the remaining OpenCodeInstruct shards without executing Hub code."""

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_python import REVISION, SOURCE


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, dest, size, digest):
    if dest.exists():
        if dest.stat().st_size != size or sha256(dest) != digest:
            raise ValueError(f"Wrong size or checksum: {dest}")
        return
    if shutil.disk_usage(dest.parent).free < size + 36 * 1024**3:
        raise OSError("Keep 36 GiB free for checkpoints")
    temp = dest.with_suffix(".part")
    for attempt in range(3):
        try:
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                temp.open("wb") as output,
            ):
                shutil.copyfileobj(response, output, 1024**2)
            if temp.stat().st_size != size or sha256(temp) != digest:
                raise OSError(f"Incomplete or corrupt download: {dest.name}")
            temp.replace(dest)
            return
        except (urllib.error.URLError, OSError):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--first", type=int, default=2)
    parser.add_argument("--end", type=int, default=50, help="Exclusive shard number")
    args = parser.parse_args()
    if not 2 <= args.first < args.end <= 50:
        parser.error("Choose a range within shards 2 through 49")
    args.source_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://huggingface.co/api/datasets/{SOURCE}/tree/{REVISION}/data", timeout=30
    ) as response:
        files = {r["path"]: r for r in json.load(response)}
    for index in range(args.first, args.end):
        name = f"train-{index:05}-of-00050.parquet"
        file = files[f"data/{name}"]
        download(
            f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/data/{name}",
            args.source_dir / name,
            file["size"],
            file["lfs"]["oid"],
        )
        print(name, file["lfs"]["oid"], flush=True)


if __name__ == "__main__":
    main()
