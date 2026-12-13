"""Interactive front end for the Bilibili voice extractor.

The launcher .bat stays pure ASCII, so every prompt and message lives here where
UTF-8 is safe. Closing the input with an empty link just exits.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PYTHON = r"D:\anaconda\envs\tts\python.exe"


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return ""


def main() -> int:
    print("=" * 46)
    print("  从 B 站视频提取音色样本")
    print("=" * 46)
    print()
    print("取字幕需要登录态。用法：先把 Edge 完全退出，")
    print("本脚本会直接从 Edge 读取 cookie。")
    print()

    url = ask("粘贴视频链接或 BV 号（直接回车退出）: ")
    if not url:
        return 0

    name = ask("音色名字（回车则只导出样本，不创建音色）: ")

    print()
    print("正在处理，音轨下载和转写可能要几分钟…")
    print()

    cmd = [PYTHON, str(HERE / "bili_voice.py"), "--url", url, "--cookies", "edge"]
    if name:
        cmd += ["--name", name, "--create"]

    return subprocess.call(cmd, cwd=str(HERE))


if __name__ == "__main__":
    sys.exit(main())
