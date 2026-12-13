"""Drive the reader UI in a real browser to prove the jump works."""

import atexit
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

TEXT = (
    "第一句比较长一些，用来凑够分段所需的字数，避免短句被合并到同一段里。\n"
    "第二句同样写长一点，这样两句话会各自成为独立的一段。"
)

results = []
CONFIG_PATH = Path(__file__).with_name("config.json")
ORIGINAL_CONFIG = CONFIG_PATH.read_text(encoding="utf-8")
MOCK = "http://127.0.0.1:8899"
MOCK_DASHSCOPE = f"{MOCK}/api/v1/services/audio/tts/SpeechSynthesizer"


def restore_config():
    CONFIG_PATH.write_text(ORIGINAL_CONFIG, encoding="utf-8")


atexit.register(restore_config)


def check(label, ok, extra=""):
    results.append((label, ok, extra))
    print(("PASS " if ok else "FAIL ") + label + (f"  [{extra}]" if extra else ""))


with sync_playwright() as p:
    local = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("test_local_server.py"))],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(40):
        try:
            urllib.request.urlopen(f"{MOCK}/v1/audio/voices", timeout=1)
            break
        except Exception:
            time.sleep(0.1)

    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page()
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    # Start from a known state: empty library, cloud protocol, speed 1.
    page.request.post("http://127.0.0.1:8765/api/clear-cache")
    page.request.post("http://127.0.0.1:8765/api/config",
                      data={"protocol": "dashscope", "endpoint": MOCK_DASHSCOPE,
                            "rate": 1})
    page.goto("http://127.0.0.1:8765/", wait_until="load")

    # The voice list must load and pick the cloned voice.
    page.wait_for_function("document.getElementById('voice').options.length > 0", timeout=15000)
    check("音色列表加载", page.eval_on_selector("#voice", "el => el.options.length") > 0)
    labels = page.eval_on_selector_all("#voice option", "els => els.map(el => el.textContent)")
    check("音色后缀统一", all(" · " in label and "（" not in label for label in labels),
          " | ".join(labels[:3]))

    local_settings = page.request.get("http://127.0.0.1:8765/api/local-settings")
    local_data = local_settings.json()
    check("云端模式本地设置正常返回",
          local_settings.status == 200 and local_data.get("available") is False,
          f"{local_settings.status} {local_data}")

    # Split the text and confirm the preview rows are rendered and clickable.
    page.fill("#text", TEXT)
    page.click("#split")
    page.wait_for_selector("#segments div", timeout=5000)
    rows = page.eval_on_selector_all("#segments div", "els => els.length")
    check("分段预览生成", rows >= 2, f"{rows} 段")

    # Clicking a preview row must land on audio: either an existing history
    # entry gets played, or the segment is synthesized and then played.
    page.click("#segments div")
    page.wait_for_function(
        "document.getElementById('status').textContent.match(/回放|合成|第/)",
        timeout=60000,
    )
    status = page.text_content("#status")
    check("点击后开始处理", bool(status), status)

    # The generated list must contain a row, and it must be marked as playing.
    page.wait_for_selector(".hist-row", timeout=120000)
    hist_rows = page.eval_on_selector_all(".hist-row", "els => els.length")
    check("历史列表出现音频", hist_rows > 0, f"{hist_rows} 条")

    try:
        page.wait_for_selector(".hist-row.on", timeout=10000)
        playing = 1
    except Exception:
        playing = 0
    check("对应行被标记为播放中", playing >= 1, f"{playing} 行")

    text_shown = page.text_content(".hist-row .txt")
    check("历史行显示了该段文本", (text_shown or "").startswith(TEXT[:4]), text_shown)

    # Clicking a history row must switch playback without re-synthesizing.
    first_id = page.eval_on_selector(".hist-row", "el => el.dataset.id")
    page.click(".hist-row")
    page.wait_for_timeout(800)
    check("回放同一行不报错", not errors, " | ".join(errors[:2]))

    # A second click on the same preview row must reuse the generated audio.
    page.click("#segments div")
    page.wait_for_function("document.getElementById('status').textContent.includes('回放')", timeout=15000)
    check("已生成的段直接回放（不再合成）", True, page.text_content("#status"))

    audio_ok = page.evaluate(
        """async id => {
            const r = await fetch('/api/audio/' + id);
            return {status: r.status, type: (r.headers.get('content-type')||'')};
        }""",
        first_id,
    )
    check("音频可通过 /api/audio 取回", audio_ok["status"] == 200 and "audio" in audio_ok["type"],
          f"{audio_ok['status']} {audio_ok['type']}")

    revoked = page.evaluate("""() => {
        const original = URL.revokeObjectURL;
        const seen = [];
        URL.revokeObjectURL = url => seen.push(url);
        try {
            preparedUrls = ['blob:lease-a', 'blob:lease-b'];
            clearPreparedUrls();
            return seen.length === 2 && preparedUrls.length === 0;
        } finally {
            URL.revokeObjectURL = original;
        }
    }""")
    check("预生成 object URL 会释放", revoked)

    # --- API 设置面板 ------------------------------------------------------
    page.click("#apiSettings summary")
    page.wait_for_selector("#cfgEndpoint", state="visible", timeout=5000)
    check("API 设置面板可展开", True)

    placeholder = page.eval_on_selector("#cfgKey", "el => el.placeholder")
    # The placeholder shows a mask, so it must be short and never the full key.
    masked = "…" in placeholder and "已保存" in placeholder and len(placeholder) < 30
    check("Key 只显示打码预览", masked, placeholder)

    page.fill("#cfgModel", "qwen-audio-3.1-tts-plus")
    page.click("#cfgSave")
    page.wait_for_function(
        "document.getElementById('cfgStatus').textContent.includes('已保存')",
        timeout=10000,
    )
    check("保存配置", True, page.text_content("#cfgStatus"))

    page.click("#cfgTest")
    page.wait_for_function(
        "document.getElementById('cfgStatus').textContent.match(/连接正常|失败/)",
        timeout=120000,
    )
    test_status = page.text_content("#cfgStatus")
    check("测试连接可发合成请求", "连接正常" in test_status, test_status)

    # --- 语速 --------------------------------------------------------------
    rate_value = page.eval_on_selector("#cfgRate", "el => el.value")
    check("语速字段有当前值", bool(rate_value), rate_value)

    page.fill("#cfgRate", "1.5")
    page.click("#cfgSave")
    page.wait_for_function(
        "document.getElementById('cfgStatus').textContent.includes('已保存')",
        timeout=10000,
    )
    saved = page.request.get("http://127.0.0.1:8765/api/config")
    check("语速已保存到配置", (saved.json())["rate"] == 1.5, str((saved.json())["rate"]))

    page.select_option("#playbackRate", "1.5")
    page.wait_for_timeout(400)
    check("播放倍速即时生效", "1.5" in (page.text_content("#status") or ""),
          page.text_content("#status"))

    # Put it back so the rest of the run is unaffected.
    page.request.post("http://127.0.0.1:8765/api/config", data={"rate": 1})

    page.click("#cfgClearKey")
    page.wait_for_timeout(800)
    check("清除 Key 有反馈", "已清除" in (page.text_content("#cfgStatus") or ""))

    # Restoring a working key keeps the rest of the app usable.
    page.request.post("http://127.0.0.1:8765/api/config", data={"clearKey": False})

    # --- 本地模型（OpenAI 兼容） -------------------------------------------
    try:
        page.request.post("http://127.0.0.1:8765/api/config",
                          data={"protocol": "openai",
                                "endpoint": f"{MOCK}/v1/audio/speech"})
        page.reload(wait_until="load")
        page.wait_for_function("document.getElementById('voice').options.length > 0", timeout=15000)

        page.click("#apiSettings summary")
        page.wait_for_selector("#cfgProtocol", state="visible", timeout=5000)
        check("协议选择器回显本地",
              page.eval_on_selector("#cfgProtocol", "el => el.value") == "openai")
        check("本地音色自动探测",
              page.eval_on_selector("#voice", "el => el.options.length") >= 2,
              str(page.eval_on_selector("#voice", "el => el.options.length")))

        page.fill("#text", "本地模型测试文本，长度足够。")
        page.click("#play")
        page.wait_for_function(
            "document.getElementById('status').textContent.match(/第 |完成|失败/)",
            timeout=60000,
        )
        page.wait_for_selector(".hist-row", timeout=60000)
        page.wait_for_function(
            """() => {
                const text = document.getElementById('status').textContent || '';
                return text.includes('完成') || text.includes('失败');
            }""",
            timeout=30000,
        )
        local_status = page.text_content("#status")
        check("本地模型合成并播放", "完成" in local_status, local_status)
    finally:
        local.terminate()
        page.request.post("http://127.0.0.1:8765/api/config",
                          data={"protocol": "dashscope", "endpoint": "", "rate": 1})

    browser.close()

failed = [name for name, ok, _ in results if not ok]
print("\n结果:", f"{len(results) - len(failed)}/{len(results)} 通过")
sys.exit(1 if failed else 0)
