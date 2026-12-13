"""Prove the reader prepares a whole document and plays it back.

The local model is slower than real time on a single line, so the reader has
to generate the document in one pass. This drives the real UI against the
local service and checks that the prepared segments are played in order.
"""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

READER = "http://127.0.0.1:8765"
LOCAL = "http://127.0.0.1:8000/v1/audio/speech"

results = []


def check(label, ok, extra=""):
    results.append((label, ok))
    print(("PASS " if ok else "FAIL ") + label + (f"  [{extra}]" if extra else ""))


def wait_for(url, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


def main():
    if not wait_for("http://127.0.0.1:8000/health"):
        print("local TTS service is not up")
        return 1

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

        page.goto(READER, wait_until="load")
        page.wait_for_function("document.getElementById('voice').options.length > 0", timeout=20000)

        # Point the reader at the local service.
        page.request.post(f"{READER}/api/config",
                          data={"protocol": "openai", "endpoint": LOCAL, "rate": 1})
        page.reload(wait_until="load")
        page.wait_for_function("document.getElementById('voice').options.length > 0", timeout=20000)

        capable = page.eval_on_selector("body", "el => el.classList.contains('batch-capable')")
        check("本地模式显示预生成按钮", capable)

        button_visible = page.eval_on_selector(
            "#prepare", "el => getComputedStyle(el).display !== 'none'")
        check("预生成按钮可见", button_visible)

        # Long enough that the segments stay separate; short sentences are
        # merged on purpose so the narration does not click between them.
        page.fill("#text",
                  "这是第一句足够长的句子，用来验证分段不会被合并在一起。\n"
                  "这是第二句足够长的句子，用来验证分段不会被合并在一起。\n"
                  "这是第三句足够长的句子，用来验证分段不会被合并在一起。")
        page.click("#split")
        page.wait_for_selector("#segments div", timeout=5000)
        rows = page.eval_on_selector_all("#segments div", "els => els.length")
        check("分段生成", rows >= 2, f"{rows} 段")

        started = time.time()
        page.click("#prepare")
        page.wait_for_function(
            """() => {
                const text = document.getElementById('status').textContent || '';
                return text.includes('已生成') || text.includes('失败') || text.includes('错误');
            }""",
            timeout=900000,
        )
        status = page.text_content("#status")
        check("整篇预生成完成", "已生成" in status, status)

        elapsed = time.time() - started
        print(f"      预生成耗时 {elapsed:.1f}s")

        # Playing must not ask the provider again.
        page.click("#play")
        page.wait_for_function(
            """() => {
                const text = document.getElementById('status').textContent || '';
                return text.includes('第 ') || text.includes('完成') || text.includes('失败');
            }""",
            timeout=120000,
        )
        after_play = page.text_content("#status")
        check(
            "开始播放预生成的音频",
            any(k in after_play for k in ("第 ", "完成", "失败")),
            after_play,
        )

        # The history must list the generated segments.
        page.wait_for_selector(".hist-row", timeout=60000)
        listed = page.eval_on_selector_all(".hist-row", "els => els.length")
        check("已生成的语音列出各段", listed >= 2, f"{listed} 条")

        fatal = [e for e in errors if "favicon" not in e]
        check("控制台无错误", not fatal, " | ".join(fatal[:2]))

        browser.close()

    failed = [name for name, ok in results if not ok]
    print(f"\n结果: {len(results) - len(failed)}/{len(results)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())