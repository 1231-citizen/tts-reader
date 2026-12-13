"""One entry point for every launcher action.

The .bat files stay pure ASCII so cmd cannot mangle their text, which means all
wording and logic live here. Double-click 朗读器.bat, or run this file directly.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
PY_BGE = r"D:\anaconda\envs\bge_train\python.exe"
PY_TTS = r"D:\anaconda\envs\tts\python.exe"
READER = "http://127.0.0.1:8765"
MODEL = "http://127.0.0.1:8000"

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def alive(url: str, path: str = "") -> bool:
    try:
        with urllib.request.urlopen(url + path, timeout=3) as response:
            return response.status == 200
    except Exception:  # noqa: BLE001 - unreachable means not running
        return False


def reader_up() -> bool:
    return alive(READER, "/api/config")


def model_up() -> bool:
    return alive(MODEL, "/health")


def banner() -> None:
    print()
    print("=" * 50)
    print("  朗读器")
    print("=" * 50)
    print(f"  界面服务 {READER}  {'运行中' if reader_up() else '未启动'}")
    print(f"  本地模型 {MODEL}  {'运行中' if model_up() else '未启动'}")
    print("=" * 50)


def start_reader() -> None:
    if reader_up():
        print("\n界面服务已经在运行，窗口会自己打开。")
        print("如果没看到窗口，手动访问:", READER)
        return
    print("\n正在启动界面服务…")
    subprocess.Popen(
        [PY_BGE, "app.py"],
        cwd=str(HERE),
        creationflags=CREATE_NO_WINDOW,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        if reader_up():
            print("已就绪，窗口已打开。")
            return
        time.sleep(1)
    print("启动较慢，稍等一下再看。若仍无反应，查看 run-out.log")


def start_model(wait: bool = True) -> bool:
    if model_up():
        print("\n本地模型服务已经在运行，直接复用。")
        return True

    print("\n正在加载本地模型…")
    print("首次加载约 20-40 秒，需要约 8 GB 可用内存。")
    print()
    process = subprocess.Popen(
        [PY_TTS, "-u", "local_tts_server.py", "--port", "8000"],
        cwd=str(HERE),
    )
    if not wait:
        return True

    for _ in range(60):
        if model_up():
            print("\n本地模型已就绪。")
            return True
        if process.poll() is not None:
            print("\n加载失败，退出码", process.returncode)
            print("常见原因：内存不足（关掉模拟器、剪映等程序再试）")
            return False
        time.sleep(1)
    print("\n等待超时，请查看上面的加载日志。")
    return False


def start_all() -> None:
    print("\n=== 一键启动 ===")
    if not model_up():
        print("提示：本地模型需要约 8 GB 空闲内存。")
        print("如果加载失败，先关掉雷电模拟器、剪映等占用内存的程序。")
        print()
    ok = start_model(wait=True)
    if not ok:
        print("\n本地模型没起来，界面仍可以在云端模式下使用。")
    start_reader()


def gpu(mode: str) -> None:
    print()
    subprocess.call([PY_BGE, str(HERE / "gpu_mode.py"), mode], cwd=str(HERE))


def bili() -> None:
    print()
    subprocess.call([PY_TTS, str(HERE / "bili_cli.py")], cwd=str(HERE))


def stop_all() -> None:
    """Stop the reader and any local model, including one started elsewhere."""
    print("\n正在关闭…")

    try:
        request = urllib.request.Request(
            READER + "/api/shutdown",
            data=b'{"alsoModel": true}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(request, timeout=10).read()
        print("  朗读器已通知退出")
    except Exception:  # noqa: BLE001 - already down is fine
        print("  朗读器未在运行")

    time.sleep(1.5)

    # Anything still holding port 8000 belongs to a model started outside the
    # page; the menu is a deliberate user action, so clean it up too.
    if model_up():
        script = (
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" "
            "| Where-Object { $_.CommandLine -like '*local_tts_server*' } "
            "| ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, timeout=60,
            creationflags=CREATE_NO_WINDOW,
        )
        time.sleep(2)
        print("  本地模型已停止" if not model_up() else "  本地模型停止失败")
    else:
        print("  本地模型未在运行")

    print("\n全部关闭。")


def watch() -> None:
    if not (HERE / "watch_agent.py").exists():
        print("\n找不到 watch_agent.py")
        return
    print("\n正在打开子智能体状态窗口…")
    subprocess.Popen(
        [PY_BGE.replace("python.exe", "pythonw.exe"), str(HERE / "watch_agent.py")],
        cwd=str(HERE),
    )


ACTIONS = {
    "1": ("启动界面", start_reader),
    "2": ("启动本地模型", start_model),
    "3": ("一键启动（本地模型 + 界面）", start_all),
    "4": ("安静模式（限速降噪）", lambda: gpu("quiet")),
    "5": ("性能模式（满速）", lambda: gpu("performance")),
    "6": ("从 B 站提取音色", bili),
    "7": ("查看子智能体状态", watch),
    "8": ("全部关闭（朗读器 + 本地模型）", stop_all),
}


def main() -> int:
    while True:
        banner()
        for key, (label, _) in ACTIONS.items():
            print(f"  {key}. {label}")
        print("  0. 退出")
        print()

        try:
            choice = input("选择: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if choice in ("0", "q", ""):
            return 0

        action = ACTIONS.get(choice)
        if not action:
            print("\n无效选项。")
            continue

        try:
            action[1]()
        except Exception as error:  # noqa: BLE001 - keep the menu alive
            print(f"\n执行出错: {error}")

        print()
        try:
            input("按回车返回菜单…")
        except (EOFError, KeyboardInterrupt):
            return 0


if __name__ == "__main__":
    sys.exit(main())
