"""Explain and measure what the local model can actually do.

The reader plays one segment at a time, but the local model needs far longer
than the segment's duration to produce it. The numbers here decide whether the
local path is usable at all, and how the reader has to be arranged for it.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8000/v1/audio/speech"


def synth(text: str, timeout: float = 600.0) -> tuple[int, float, int]:
    body = json.dumps({
        "model": "local", "input": text, "voice": "local", "speed": 1.0,
    }).encode()
    request = urllib.request.Request(
        URL, data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        blob = response.read()
    return response.status, time.time() - started, len(blob)


def duration(blob) -> float:
    """Duration from the byte count; the service writes placeholder RIFF sizes."""
    size = blob if isinstance(blob, int) else len(blob)
    return (size - 44) / (24000 * 2)


def main() -> int:
    print("=== 单段：长度对耗时的影响 ===")
    for text in [
        "短句。",
        "这是一句稍长一些的测试文本，用来观察合成耗时的变化。",
        "这是一段更长的文本，用来观察合成耗时是否随长度线性增长，同时确认批量处理时的实际表现。",
    ]:
        status, elapsed, size = synth(text)
        print(f"  {len(text):>3} 字 → {elapsed:6.1f}s, {duration(size):5.2f}s 音频 "
              f"({duration(size) / elapsed:.3f}x 实时)  [{status}]")

    print("\n=== 批量：并发 8 / 16 ===")
    import concurrent.futures

    for count in (8, 16):
        text = "这是一句用于批量测试的文本，长度适中。"
        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
            futures = [pool.submit(synth, text) for _ in range(count)]
            results = [f.result() for f in futures]
        elapsed = time.time() - started
        total = sum(duration(size) for _, _, size in results)
        print(f"  {count:>2} 并发 → {elapsed:6.1f}s, 共 {total:6.2f}s 音频 "
              f"({total / elapsed:.3f}x 实时)")

    print("\n结论：")
    print("  逐段朗读时每段都要等十几秒，体验不可用；")
    print("  必须先整篇预生成，再顺序播放。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())