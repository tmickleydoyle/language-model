"""Fit the v1.1 full-file adapter on a Mac without replacing the installed model."""

import argparse
import json
import logging
import shutil
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_conversation import train
from scripts.train_python import GIB, vm_bytes


def training_guard(data, output):
    if sys.platform != "darwin":
        raise RuntimeError("This local memory guard requires macOS vm_stat")
    start = vm_bytes()
    memory = start["Pages free"] + start["File-backed pages"]
    disk = shutil.disk_usage(output.parent).free
    if memory < 14 * GIB or disk < 24 * GIB + 256 * 1024**2:
        raise RuntimeError(
            "Need 14 GiB RAM headroom and 24.25 GiB free disk for training; "
            f"found {memory / GIB:.2f} GiB RAM and {disk / GIB:.2f} GiB disk"
        )
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def guard():
        for root in (PROJECT_ROOT, data, data.parent, output, output.parent):
            if any((root / name).exists() for name in ("STOP", "CANCELLED")):
                raise InterruptedError(f"Training stopped in {root}")
        if shutil.disk_usage(output.parent).free < 24 * GIB:
            raise RuntimeError("Need 24 GiB disk reserve")
        if vm_bytes()["Swapouts"] - start["Swapouts"] > 128 * 1024**2:
            raise MemoryError("Swap grew by more than 128 MiB")
        with client.open("http://127.0.0.1:11434/api/ps", timeout=4) as response:
            if json.load(response)["models"]:
                raise InterruptedError(
                    "Ollama is in use; leaving resident models alone"
                )

    return guard


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "tokenizer", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    guard = training_guard(args.data, args.output)
    train(**vars(args), guard=guard, applications=True)
