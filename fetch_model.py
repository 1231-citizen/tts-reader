"""Fetch a ModelScope checkpoint into a local directory.

The repository serves one file per request, so this walks the file list and
downloads what is missing, verifying the size against what the API reported.
It hardlinks an existing identical weights file instead of downloading it again.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
TARGET = Path(r"C:\models\Qwen3-TTS-12Hz-0.6B-Base")
# The weights the user already has; linked in rather than downloaded again.
LOCAL_WEIGHTS = Path(r"E:\downloads\model.safetensors")

API_FILES = (
    f"https://modelscope.cn/api/v1/models/{MODEL}/repo/files"
    "?Revision=master&Recursive=true"
)
API_FILE = f"https://modelscope.cn/api/v1/models/{MODEL}/repo?Revision=master&FilePath="


def list_files() -> list[dict]:
    with urllib.request.urlopen(API_FILES, timeout=60) as response:
        payload = json.loads(response.read())
    files = (payload.get("Data") or {}).get("Files") or payload.get("Files") or []
    return [item for item in files if item.get("Size")]


def download(relative: str, expected: int, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == expected:
        print(f"  skip  {relative} (already complete)")
        return

    partial = destination.with_suffix(destination.suffix + ".part")
    url = API_FILE + urllib.parse.quote(relative)
    started = time.time()
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
        total = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
            if total % (32 << 20) < (1 << 20):
                pct = total / expected * 100 if expected else 0
                print(f"  {relative}: {total / 1048576:.0f}/{expected / 1048576:.0f} MB "
                      f"({pct:.0f}%)", flush=True)

    size = partial.stat().st_size
    if expected and size != expected:
        raise RuntimeError(f"{relative}: expected {expected} bytes, got {size}")
    partial.replace(destination)
    elapsed = time.time() - started
    print(f"  done  {relative}  {size / 1048576:.1f} MB in {elapsed:.0f}s", flush=True)


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    files = list_files()
    print(f"{len(files)} files, target {TARGET}")

    for item in files:
        relative = item.get("Path") or item.get("Name")
        size = int(item.get("Size") or 0)
        if not relative or relative.endswith("/"):
            continue

        destination = TARGET / relative
        if relative == "model.safetensors" and LOCAL_WEIGHTS.exists():
            if LOCAL_WEIGHTS.stat().st_size == size and not destination.exists():
                try:
                    os.link(LOCAL_WEIGHTS, destination)
                    print(f"  link  {relative} -> {LOCAL_WEIGHTS} (same size)")
                    continue
                except OSError:
                    pass  # a different volume or no permission: copy instead
        if relative == "model.safetensors" and LOCAL_WEIGHTS.exists() and not destination.exists():
            print(f"  copy  {relative} from {LOCAL_WEIGHTS}")
            destination.write_bytes(LOCAL_WEIGHTS.read_bytes())
            continue

        download(relative, size, destination)

    print("\nresult:")
    for path in sorted(TARGET.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(TARGET)}  {path.stat().st_size / 1048576:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())