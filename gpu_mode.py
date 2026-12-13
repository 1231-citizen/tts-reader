"""Switch the GPU between a quiet and a full-performance profile.

Run by the .bat launchers, which stay pure ASCII so cmd cannot mangle their
text. All wording lives here, where Python handles UTF-8 correctly.

    python gpu_mode.py quiet         # lock 900 MHz, balanced power plan
    python gpu_mode.py performance   # release the lock, high performance
    python gpu_mode.py status
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

SMI = r"C:\Windows\System32\nvidia-smi.exe"
BALANCED = "381b4222-f694-41f0-9685-ff5bb260df2e"
HIGH_PERF = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"


def run(cmd: list[str]) -> tuple[int, str]:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return done.returncode, (done.stdout or done.stderr or "").strip()
    except Exception as error:  # noqa: BLE001 - reported to the user
        return 1, str(error)


def gpu_status() -> str:
    code, out = run([SMI, "--query-gpu=clocks.gr,clocks.max.gr,power.draw,"
                            "power.limit,temperature.gpu,utilization.gpu",
                     "--format=csv,noheader"])
    return out if code == 0 else f"读取失败：{out}"


def quiet() -> int:
    print("=" * 44)
    print("  安静模式")
    print("=" * 44)
    print()
    print("GPU 频率锁到 900 MHz（默认 boost 2100）")
    print("功耗约 60 W，风扇不会再拉满")
    print("代价：语音合成速度约慢一倍")
    print()

    print("[1/3] 锁定 GPU 频率 900 MHz")
    code, out = run([SMI, "-lgc", "900"])
    print(f"  {out or '完成'}")
    if code != 0:
        print("  锁定失败，可能需要在管理员权限下运行")

    print("[2/3] 电源计划切到平衡")
    run(["powercfg", "/setactive", BALANCED])
    print("  完成")

    print("[3/3] CPU 上限 90%")
    run(["powercfg", "/setacvalueindex", BALANCED, "SUB_PROCESSOR", "PROCTHROTTLEMAX", "90"])
    run(["powercfg", "/setdcvalueindex", BALANCED, "SUB_PROCESSOR", "PROCTHROTTLEMAX", "90"])
    run(["powercfg", "/setactive", BALANCED])
    print("  完成")

    print()
    print("=== 当前状态 ===")
    print(gpu_status())
    print()
    print("想恢复性能，运行「性能模式.bat」")
    return 0


def performance() -> int:
    print("=" * 44)
    print("  性能模式")
    print("=" * 44)
    print()
    print("解除 GPU 频率锁定，恢复到 boost 2100 MHz")
    print("电源计划切回高性能，CPU 上限 100%")
    print()
    print("注意：风扇会重新拉满。如果安静模式下声音消失，")
    print("说明本是风扇问题，建议先清灰。")
    print()

    print("[1/3] 解除 GPU 频率锁定")
    code, out = run([SMI, "-rgc"])
    print(f"  {out or '完成'}")

    print("[2/3] 电源计划切回高性能")
    run(["powercfg", "/setactive", HIGH_PERF])
    print("  完成")

    print("[3/3] CPU 上限 100%")
    run(["powercfg", "/setacvalueindex", HIGH_PERF, "SUB_PROCESSOR", "PROCTHROTTLEMAX", "100"])
    run(["powercfg", "/setdcvalueindex", HIGH_PERF, "SUB_PROCESSOR", "PROCTHROTTLEMAX", "100"])
    run(["powercfg", "/setactive", HIGH_PERF])
    print("  完成")

    print()
    print("=== 当前状态 ===")
    print(gpu_status())
    return 0


def is_admin() -> bool:
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001 - assume not
        return False


def relaunch_elevated() -> bool:
    """Ask Windows for an elevated copy of this script; True if it started."""
    try:
        import ctypes
        params = " ".join(
            f'"{a}"' for a in [str(pathlib.Path(__file__).resolve())] + sys.argv[1:]
        )
        result = ctypes.windll.shell32.ShellExecuteW(
            None, "runas", sys.executable, params, None, 1
        )
        return result > 32
    except Exception:  # noqa: BLE001 - reported by the caller
        return False


def main() -> int:
    mode = (sys.argv[1] if len(sys.argv) > 1 else "status").lower()

    # Changing clocks and power plans needs administrator rights; the menu
    # launcher is not elevated, so ask for it here instead of failing silently.
    if mode in ("quiet", "q", "performance", "perf", "p") and not is_admin():
        print("需要管理员权限，正在请求提权…")
        if relaunch_elevated():
            print("已在新窗口打开，请在那里确认结果。")
        else:
            print("提权被拒绝，设置未改变。")
        return 0
    if mode in ("quiet", "q"):
        return quiet()
    if mode in ("performance", "perf", "p"):
        return performance()
    print("=== GPU 当前状态 ===")
    print(gpu_status())
    return 0


if __name__ == "__main__":
    sys.exit(main())
