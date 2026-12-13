"""Verify the local-model settings panel works in the real UI."""

import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

READER = "http://127.0.0.1:8765"
LOCAL_HEALTH = "http://127.0.0.1:8000/health"


def main():
    # Make sure the local service is up.
    try:
        urllib.request.urlopen(LOCAL_HEALTH, timeout=3)
    except Exception:
        print("本地模型服务未运行")
        return 1

    results = []

    def check(label, ok, extra=""):
        results.append((label, ok))
        print(("PASS " if ok else "FAIL ") + label + (f"  [{extra}]" if extra else ""))

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.goto(READER, wait_until="load")
        page.wait_for_function("document.getElementById('voice').options.length > 0", timeout=20000)

        # Switch to local mode so the settings panel appears.
        page.request.post(f"{READER}/api/config",
                          data={"protocol": "openai",
                                "endpoint": "http://127.0.0.1:8000/v1/audio/speech"})
        page.reload(wait_until="load")
        page.wait_for_timeout(1500)

        page.click("#apiSettings summary")
        page.wait_for_timeout(500)

        panel_visible = page.eval_on_selector("#localSettings", "el => !el.hidden")
        check("本地模型设置面板出现", panel_visible)
        inline = page.eval_on_selector("#localSettings", "el => el.tagName === 'SECTION'")
        check("本地参数已并入连接设置", inline)

        model_value = page.eval_on_selector("#localModel", "el => el.value")
        check("回填当前模型", "Qwen3-TTS" in model_value, model_value[-36:])

        batch_value = page.eval_on_selector("#localBatch", "el => el.value")
        check("回填批量大小", batch_value == "16", batch_value)

        # Change batch size and save.
        page.fill("#localBatch", "8")
        page.click("#localSave")
        page.wait_for_function(
            """() => (document.getElementById('cfgStatus').textContent || '').includes('已保存')""",
            timeout=20000,
        )
        status = page.text_content("#cfgStatus")
        check("保存设置成功", "已保存" in status, status)

        # Verify it actually changed the service.
        data = page.request.get(f"{READER}/api/local-settings").json()
        check("批量设置已生效", data["settings"]["batchSize"] == 8,
              str(data["settings"]["batchSize"]))

        # Restore the value.
        page.request.post(f"{READER}/api/local-settings", data={"batchSize": 16})

        browser.close()

    failed = [name for name, ok in results if not ok]
    print(f"\n结果: {len(results) - len(failed)}/{len(results)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
