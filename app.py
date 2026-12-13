#!/usr/bin/env python
"""A dedicated text-to-speech reader built on the DashScope voice API.

The app is a small local web server: it serves a single page, splits the text
into speakable segments, and synthesizes each segment on demand. The page
fetches one segment at a time and starts playing as soon as the first one is
ready, so a long text begins speaking in about a second instead of waiting for
the whole document.

Voices come from the 外部应用 voice library when it exists, so a cloned
voice is available without copying its identifier around.

Usage:
    python app.py                 # opens http://127.0.0.1:8765
    python app.py --port 9000
    python app.py --no-browser
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import sys
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_ENDPOINT = (
    "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"
)

# Voices the service publishes, used when no local library is present.
PRESET_VOICES = {
    "qwen-audio-3.1-tts-plus": [
        "longanlingxin_v3.1",
        "longanhuan_v3.1",
        "longanfengyue_v3.1",
        "xunanchuan_v3.1",
    ],
    "qwen3-tts-flash": [
        "Cherry", "Serena", "Ethan", "Chelsie", "Dylan",
        "Jada", "Sunny", "Katerina", "Nofish", "Elias", "Marcus", "Roy",
    ],
    "cosyvoice-v3-flash": [
        "longanyang", "longanhuan", "longhuhu_v3", "longpaopao_v3",
        "longshanshan_v3", "longxian_v3", "longling_v3",
    ],
}

# Models that accept a free-form delivery instruction.
INSTRUCTION_MODELS = {"qwen-audio-3.1-tts-plus", "qwen-audio-3.1-tts-flash"}

HERE = pathlib.Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache"
MANIFEST = CACHE_DIR / "index.json"
MANIFEST_LOCK = threading.Lock()
CONFIG = HERE / "config.json"

# Optional local voice library. If the file exists its cloned voices are
# listed alongside the cloud presets; if it does not, nothing breaks.
VOICE_LIBRARY = HERE / "voices" / "voices.json"


def load_config() -> dict:
    """The settings the user edited on the page."""
    try:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:  # noqa: BLE001 - a missing file is the first run
        pass
    return {}


def save_config(config: dict) -> None:
    CONFIG.write_text(
        json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8"
    )


LOCAL_PYTHON_DEFAULT = r"D:\anaconda\envs\tts\python.exe"
LOCAL_SCRIPT = HERE / "local_tts_server.py"
_model_proc: "subprocess.Popen | None" = None
_model_lock = threading.Lock()


def local_python() -> str:
    """The interpreter that has torch and the model dependencies."""
    config = load_config()
    return str(config.get("localPython") or LOCAL_PYTHON_DEFAULT)


def model_healthy() -> bool:
    """Whether the service answers right now, whoever started it."""
    try:
        with urllib.request.urlopen(f"{local_service_root()}/health", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - no answer means not running
        return False


def model_state() -> dict:
    with _model_lock:
        proc = _model_proc
        alive = proc is not None and proc.poll() is None
        pid = proc.pid if alive else None
    return {
        "running": model_healthy(),
        "managed": alive,
        "pid": pid,
        "python": local_python(),
        "pythonExists": pathlib.Path(local_python()).exists(),
        "scriptExists": LOCAL_SCRIPT.exists(),
    }


def start_model() -> dict:
    """Spawn the local service in the background."""
    global _model_proc
    if model_healthy():
        return {"ok": True, "message": "本地模型已在运行"}

    with _model_lock:
        if _model_proc is not None and _model_proc.poll() is None:
            return {"ok": True, "message": "正在加载中，请稍候"}
        if not pathlib.Path(local_python()).exists():
            return {"ok": False, "error": f"找不到 Python 解释器：{local_python()}"}
        if not LOCAL_SCRIPT.exists():
            return {"ok": False, "error": "找不到 local_tts_server.py"}
        try:
            _model_proc = subprocess.Popen(
                [local_python(), "-u", str(LOCAL_SCRIPT), "--port", "8000"],
                cwd=str(HERE),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as error:  # noqa: BLE001 - reported to the page
            return {"ok": False, "error": str(error)}
    return {"ok": True, "message": "已开始加载，约 20–40 秒"}


def shutdown_server(also_model: bool = True) -> dict:
    """Stop the HTTP server, and the model when this page started it.

    The response has to leave before the process dies, so the exit is delayed a
    moment; `os._exit` is used because `serve_forever` holds the main thread.
    """
    stopped = []
    if also_model:
        with _model_lock:
            proc = _model_proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                    stopped.append("本地模型")
                except Exception:  # noqa: BLE001 - best effort
                    try:
                        proc.kill()
                        stopped.append("本地模型")
                    except Exception:
                        pass

    # A model started elsewhere keeps running; the reply should say so instead
    # of implying a clean shutdown.
    leftover = ""
    if model_healthy():
        leftover = "本地模型仍在运行（不是本页启动的），需要从命令行或菜单关闭"

    def _exit() -> None:
        # Give the socket a moment to flush the JSON reply.
        time.sleep(0.6)
        os._exit(0)

    threading.Thread(target=_exit, daemon=True).start()
    detail = f"已停止{'、'.join(stopped)}，" if stopped else ""
    return {"ok": True, "message": f"{detail}朗读器正在退出", "leftover": leftover}


def stop_model() -> dict:
    """Stop the service, but only when this page started it."""
    global _model_proc
    with _model_lock:
        proc = _model_proc
        if proc is None or proc.poll() is not None:
            _model_proc = None
            return {"ok": False, "error": "这个服务不是从本页面启动的，无法在这里停止"}
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:  # noqa: BLE001 - escalate to a hard kill
            try:
                proc.kill()
            except Exception:
                pass
        _model_proc = None
    return {"ok": True, "message": "本地模型已停止"}


def local_service_root() -> str:
    """The base URL of the local service.

    The address is remembered separately from the active provider: a voice is
    stored locally even while the reader talks to the cloud, so the local
    service has to be reachable regardless of the current protocol.
    """
    config = load_config()
    base = str(config.get("openaiEndpoint") or "").strip()
    if not base:
        base = "http://127.0.0.1:8000/v1/audio/speech"

    for suffix in ("/audio/speech", "/speech"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base or "http://127.0.0.1:8000"


def local_admin_request(path: str, payload: dict | None = None) -> tuple[int, dict]:
    """Call an administration route on the local service."""
    url = f"{local_service_root()}{path}"
    data = json.dumps(payload or {}).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    request = urllib.request.Request(
        url, data=data, headers=headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        try:
            return error.code, json.loads(body)
        except json.JSONDecodeError:
            return error.code, {"error": body[:300]}
    except Exception as error:  # noqa: BLE001 - the message is the result
        return 0, {"error": f"无法连接本地模型服务：{error}"}


CUSTOM_VOICES = HERE / "custom-voices.json"
CUSTOM_DIR = HERE / "voices"
ENROLLMENT_PATH = "/api/v1/services/audio/tts/customization"
ENROLL_TARGET_MODEL = "qwen-audio-3.1-tts-plus"


def load_custom_voices() -> dict:
    """The voices this reader created, keyed by name."""
    try:
        data = json.loads(CUSTOM_VOICES.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - a missing file is the first run
        return {}


def save_custom_voices(voices: dict) -> None:
    CUSTOM_VOICES.write_text(
        json.dumps(voices, ensure_ascii=False, indent=1), encoding="utf-8"
    )


DASHSCOPE_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"


def customization_url() -> str:
    """The enrollment route, which always lives on the cloud service.

    It must not follow the active protocol: in local mode `endpoint()` is the
    local model server, and asking it to enroll a voice hits a path it does not
    have, which is why voice creation used to fail on both halves at once.
    """
    config = load_config()
    base = str(config.get("cloudEndpoint") or "").strip()
    if not base:
        base = endpoint() if protocol() == "dashscope" else DASHSCOPE_ENDPOINT
    for suffix in ("/services/audio/tts/SpeechSynthesizer", "/audio/tts/SpeechSynthesizer"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if not base.endswith("/api/v1"):
        base = base.rstrip("/") + "/api/v1"
    return base + "/services/audio/tts/customization"


def delete_cloud_voice(voice_id: str) -> str:
    """Remove the voice from the cloud service; returns a message on failure."""
    if not voice_id:
        return ""
    try:
        _post_json(customization_url(), {
            "model": "voice-enrollment",
            "input": {"action": "delete_voice", "voice_id": voice_id},
        })
        return ""
    except Exception as error:  # noqa: BLE001 - reported, not raised
        text = str(error)
        # A voice that was never deployed cannot be deleted, which is fine.
        if "not exist" in text.lower() or "invalid" in text.lower():
            return ""
        return text


def enroll_cloud_voice(name: str, audio: bytes, transcript: str,
                      language: str = "zh") -> tuple[str, str]:
    """Register the clip with the cloud service and wait until it is usable.

    Enrollment returns immediately with a deploying voice, so the status is
    polled until the service reports OK. The transcript is not used here: the
    cloud service ignores it, and a cross-language clip is what makes a clone
    sound muffled.
    """
    prefix = "".join(c for c in name.lower() if c.isascii() and c.isalnum())[:10] or "voice"
    body = {
        "model": "voice-enrollment",
        "input": {
            "action": "create_voice",
            "target_model": ENROLL_TARGET_MODEL,
            "prefix": prefix,
            # The declared type has to match the bytes, so it is sniffed.
            "audio": ("data:" + ("audio/mpeg" if audio[:3] == b"ID3" or audio[:2] == b"\xff\xfb" else "audio/wav")
                      + ";base64," + base64.b64encode(audio).decode("ascii")),
            "language_hints": [language or "zh"],
            "max_prompt_audio_length": 30.0,
        },
    }
    url = customization_url()

    result = _post_json(url, body)
    voice_id = str(result.get("output", {}).get("voice_id", "")).strip()
    if not voice_id:
        return "", "服务没有返回 voice_id"

    # Deployment is asynchronous; a short poll avoids handing back a voice the
    # user cannot use yet.
    for _ in range(30):
        try:
            state = _post_json(url, {
                "model": "voice-enrollment",
                "input": {"action": "query_voice", "voice_id": voice_id},
            })
            status = str(state.get("output", {}).get("status", "")).upper()
        except RuntimeError:
            status = ""
        if status == "OK":
            return voice_id, ""
        time.sleep(2)

    return voice_id, "已登记，但服务仍在部署中，稍后可用"


def prepare_voice_audio(raw: bytes) -> dict:
    """Normalize an uploaded clip without importing third-party modules here.

    The codec helper lives in local_tts_server.py, which already owns the audio
    dependencies. The reader itself remains standard-library only.
    """
    suffix = ".mp3" if raw[:3] == b"ID3" or raw[:2] == b"\xff\xfb" else ".wav"
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            prefix="tts-voice-", suffix=suffix, delete=False
        ) as handle:
            handle.write(raw)
            temp_path = handle.name
        result = subprocess.run(
            [sys.executable, str(HERE / "local_tts_server.py"),
             "--prepare-audio", temp_path],
            capture_output=True,
            timeout=60,
            check=False,
        )
    finally:
        if temp_path:
            try:
                pathlib.Path(temp_path).unlink(missing_ok=True)
            except OSError:
                pass

    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(detail[-500:] or "音频处理进程失败")
    try:
        data = json.loads(result.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("音频处理没有返回有效结果") from error
    if not data.get("ok"):
        raise RuntimeError(str(data.get("error") or "音频处理失败"))
    return data


def pick_folder(initial: str = "") -> str:
    """Open the native folder dialog and return the chosen path.

    Tk runs its own event loop, so it must not be created on a worker that is
    already inside one; the caller runs this on a plain thread. The dialog is
    cancelled by closing it, which raises nothing.
    """
    import tkinter
    from tkinter import filedialog

    # A hidden root keeps the dialog from being parented to an invisible window
    # that never appears.
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        chosen = filedialog.askdirectory(
            parent=root,
            title="选择文件夹",
            initialdir=initial if initial and pathlib.Path(initial).is_dir() else None,
            mustexist=True,
        )
    finally:
        root.destroy()
    return chosen or ""


def protocol() -> str:
    value = str(load_config().get("protocol", "")).strip().lower()
    return value if value in PROTOCOLS else DEFAULT_PROTOCOL


def endpoint() -> str:
    value = str(load_config().get("endpoint", "")).strip()
    if value:
        return value
    if protocol() == "openai":
        # The usual place for a local server; the user edits it if not.
        return "http://127.0.0.1:8000/v1/audio/speech"
    return DEFAULT_ENDPOINT


def api_key() -> str:
    """Configured key first, then the environment."""
    key = str(load_config().get("apiKey", "")).strip()
    if key:
        return key

    return os.environ.get("DASHSCOPE_API_KEY", "").strip()


PROTOCOLS = ("dashscope", "openai")
DEFAULT_PROTOCOL = "dashscope"

DEFAULT_RATE = 1.0
RATE_MIN, RATE_MAX = 0.5, 2.0


def configured_rate() -> float:
    """The synthesis rate, clamped so an odd value cannot break a request."""
    try:
        value = float(load_config().get("rate", DEFAULT_RATE))
    except (TypeError, ValueError):
        return DEFAULT_RATE
    return min(RATE_MAX, max(RATE_MIN, value))


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 12:
        return "*" * len(key)
    return f"{key[:6]}…{key[-4:]}"


LOCAL_VOICE_GUESSES = ["alloy", "echo", "fable", "nova", "onyx", "shimmer"]


def local_voices() -> list[dict]:
    """The voices a local OpenAI-compatible server offers.

    The configured list wins; otherwise the server is asked, and only when that
    fails are the common OpenAI voice names used as a starting point.
    """
    configured = str(load_config().get("openaiVoices", "")).strip()
    names = [name.strip() for name in configured.split(",") if name.strip()]

    if not names:
        base = endpoint()
        for suffix in ("/audio/speech", "/speech"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        try:
            with urllib.request.urlopen(f"{base}/audio/voices", timeout=5) as response:
                data = json.loads(response.read())
            listed = data.get("voices") if isinstance(data, dict) else data
            if isinstance(listed, list):
                for item in listed:
                    name = item.get("id") if isinstance(item, dict) else item
                    if isinstance(name, str) and name.strip():
                        names.append(name.strip())
        except Exception:  # noqa: BLE001 - a server may not implement the route
            pass

    if not names:
        names = list(LOCAL_VOICE_GUESSES)

    model = str(load_config().get("model", "")).strip() or "tts-1"
    return [
        {"id": name, "label": f"{name} · 本地", "model": model, "instruction": False}
        for name in dict.fromkeys(names)
    ]


_VOICE_CACHE_LOCK = threading.Lock()
_VOICE_CACHE_KEY: tuple | None = None
_VOICE_CACHE_AT = 0.0
_VOICE_CACHE: list[dict] = []
VOICE_CACHE_SECONDS = 30.0


def invalidate_voice_cache() -> None:
    global _VOICE_CACHE_KEY, _VOICE_CACHE_AT
    with _VOICE_CACHE_LOCK:
        _VOICE_CACHE_KEY = None
        _VOICE_CACHE_AT = 0.0


def _voice_cache_key() -> tuple:
    config = load_config()
    try:
        custom_mtime = CUSTOM_VOICES.stat().st_mtime_ns
    except OSError:
        custom_mtime = 0
    try:
        library_mtime = VOICE_LIBRARY.stat().st_mtime_ns
    except OSError:
        library_mtime = 0
    return (
        protocol(),
        str(config.get("endpoint") or ""),
        str(config.get("openaiVoices") or ""),
        str(config.get("model") or ""),
        custom_mtime,
        library_mtime,
    )


def available_voices(force: bool = False) -> list[dict]:
    """Cloned voices from the local library first, then the published presets."""
    global _VOICE_CACHE_KEY, _VOICE_CACHE_AT, _VOICE_CACHE
    cache_key = _voice_cache_key()
    with _VOICE_CACHE_LOCK:
        if (not force and _VOICE_CACHE_KEY == cache_key
                and time.monotonic() - _VOICE_CACHE_AT < VOICE_CACHE_SECONDS):
            return [dict(voice) for voice in _VOICE_CACHE]

    if protocol() == "openai":
        # The local service stores its own copy of every custom voice, so its
        # list already contains them; adding them again would duplicate them.
        voices = local_voices()
        with _VOICE_CACHE_LOCK:
            _VOICE_CACHE_KEY = cache_key
            _VOICE_CACHE_AT = time.monotonic()
            _VOICE_CACHE = [dict(voice) for voice in voices]
        return voices

    voices: list[dict] = []
    seen: set[str] = set()

    for name, entry in sorted(load_custom_voices().items()):
        cloud_id = str(entry.get("cloudVoiceId", "")).strip()
        if not cloud_id or cloud_id in seen:
            continue
        seen.add(cloud_id)
        voices.append({
            "id": cloud_id,
            "label": f"{name} · 云端",
            "model": ENROLL_TARGET_MODEL,
            "instruction": False,
        })

    try:
        data = json.loads(VOICE_LIBRARY.read_text(encoding="utf-8"))
        clones = []
        for voice in data.get("voices", []):
            identifier = str(voice.get("id", "")).strip()
            if not identifier or identifier in seen:
                continue
            # The local record can lag behind the service, so only an explicit
            # failure is a reason to hide a voice the user created.
            if str(voice.get("status", "")).lower() in {"failed", "error", "deleted"}:
                continue
            name = str(voice.get("name") or "").strip()
            # Enrollment probes are named after their identifier; only a voice
            # the user actually named is worth offering.
            if not name or "ttprobe" in name or "tref" in name or name == identifier:
                continue
            clones.append((voice, identifier, name))
        clones.sort(key=lambda item: item[2].lower())
        for voice, identifier, name in clones:
            seen.add(identifier)
            voices.append({
                "id": identifier,
                "label": f"{name} · 克隆",
                "model": {
                    "qwen_audio31_tts_plus": "qwen-audio-3.1-tts-plus",
                }.get(str(voice.get("model", "")), "qwen-audio-3.1-tts-plus"),
                "instruction": True,
            })
    except Exception:  # noqa: BLE001
        pass

    for model, names in PRESET_VOICES.items():
        for name in names:
            identifier = f"preset:{model}:{name}"
            if identifier in seen:
                continue
            seen.add(identifier)
            voices.append({
                "id": name,
                "label": f"{name} · 云端",
                "model": model,
                "instruction": model in INSTRUCTION_MODELS,
            })

    with _VOICE_CACHE_LOCK:
        _VOICE_CACHE_KEY = cache_key
        _VOICE_CACHE_AT = time.monotonic()
        _VOICE_CACHE = [dict(voice) for voice in voices]
    return voices


def read_manifest() -> dict:
    """The record of every segment that was generated, keyed by cache key."""
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a missing or damaged index is a fresh start
        return {}


def record_segment(cache_key: str, text: str, voice: str, model: str,
                   instruction: str, size: int, rate: float = DEFAULT_RATE) -> None:
    """Remember a segment so it can be listed and replayed later."""
    with MANIFEST_LOCK:
        entries = read_manifest()
        if cache_key in entries:
            return
        entries[cache_key] = {
            "text": text,
            "voice": voice,
            "model": model,
            "instruction": instruction,
            "rate": rate,
            # 16-bit mono at 24 kHz, which is what the service returns.
            "seconds": round(size / (24000 * 2), 2),
            "bytes": size,
            "createdAt": int(__import__("time").time()),
        }
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(
            json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8"
        )


def segment_cache_key(text: str, voice: str, model: str,
                      instruction: str, rate: float) -> str:
    return hashlib.sha256(
        f"{model}|{voice}|{instruction}|{rate}|{text}".encode("utf-8")
    ).hexdigest()


def remember_audio(cache_key: str, blob: bytes, text: str, voice: str,
                   model: str, instruction: str, rate: float) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{cache_key}.wav").write_bytes(blob)
    record_segment(cache_key, text, voice, model, instruction, len(blob), rate)


def synthesize(text: str, voice: str, model: str,
               instruction: str) -> tuple[bytes, str]:
    """Return the audio bytes for one segment and the key it was cached under."""
    instruction = instruction.strip()
    rate = configured_rate()
    cache_key = segment_cache_key(text, voice, model, instruction, rate)
    cached = CACHE_DIR / f"{cache_key}.wav"
    if cached.exists():
        blob = cached.read_bytes()
        record_segment(cache_key, text, voice, model, instruction, len(blob), rate)
        return blob, cache_key

    if protocol() == "openai":
        blob = _speak_openai(text, voice, model, rate)
    else:
        blob = _speak_dashscope(text, voice, model, instruction, rate)

    remember_audio(cache_key, blob, text, voice, model, instruction, rate)
    return blob, cache_key


def _speak_dashscope(text: str, voice: str, model: str,
                    instruction: str, rate: float) -> bytes:
    payload = {
        "model": model,
        "input": {
            "text": text,
            "voice": voice,
            # 24 kHz stays uncompressed: the mp3 encoder cuts everything above
            # about 886 Hz, which removes the consonants that carry meaning.
            "format": "wav",
            "sample_rate": 24000,
        },
    }
    if instruction and model in INSTRUCTION_MODELS:
        payload["input"]["instruction"] = instruction
        payload["input"]["optimize_instructions"] = True
    # The service default is already 1.0, so only a change is sent.
    if abs(rate - DEFAULT_RATE) > 0.001:
        payload["parameters"] = {"rate": round(rate, 2)}

    result = _post_json(endpoint(), payload)
    audio = result.get("output", {}).get("audio", {})
    if audio.get("data"):
        return base64.b64decode(audio["data"])
    if audio.get("url"):
        with urllib.request.urlopen(audio["url"], timeout=180) as response:
            return response.read()
    raise RuntimeError("服务没有返回音频")


def _speak_openai(text: str, voice: str, model: str, rate: float) -> bytes:
    """Ask an OpenAI-compatible server for speech and take the raw bytes.

    A local server usually needs no key, so the header is only sent when one is
    configured. `response_format` is left out on purpose: several local servers
    reject it, and wav is their default.
    """
    payload = {
        "model": model or "tts-1",
        "input": text,
        "voice": voice,
        "speed": round(rate, 2),
    }
    headers = {"Content-Type": "application/json"}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    request = urllib.request.Request(
        endpoint(),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            content_type = response.headers.get("Content-Type", "")
            blob = response.read()
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        raise RuntimeError(explain(body)) from error
    except urllib.error.URLError as error:
        raise RuntimeError(explain(str(error.reason))) from error

    if "json" in content_type.lower():
        # Some servers answer with JSON either way; take the audio inside it.
        try:
            data = json.loads(blob)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"服务返回了无法解析的 JSON：{blob[:120]!r}") from error
        for path in (("audio", "data"), ("data",), ("audio",)):
            node = data
            for key_ in path:
                node = node.get(key_) if isinstance(node, dict) else None
            if isinstance(node, str) and node:
                return base64.b64decode(node)

    if not blob:
        raise RuntimeError("本地模型没有返回音频")
    return blob


def _post_json(url: str, payload: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        raise RuntimeError(explain(body)) from error
    except urllib.error.URLError as error:
        raise RuntimeError(explain(str(error.reason))) from error
    except json.JSONDecodeError as error:
        raise RuntimeError("服务返回了无法解析的 JSON") from error


def explain(body: str) -> str:
    """Turn a provider error into something the user can act on."""
    data: dict = {}
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            data = parsed
    except (TypeError, json.JSONDecodeError):
        pass

    code = str(data.get("code") or data.get("error_code") or "").strip()
    message = str(data.get("message") or data.get("error") or "").strip()
    text = " ".join((code, message, body)).lower()

    if "undeployed" in text or ("411" in text and (
            "engine error" in text or "speak operation failed" in text)):
        return ("这个音色在云端还没部署完成（UNDEPLOYED），暂时不能用来朗读。"
                "换一个音色，或等几分钟再试；如果一直不行，删掉重新创建。")
    if "428" in text:
        return "这个音色不接受自定义语气，换 Qwen-Audio 音色或清空语气"
    if "418" in text:
        return "音色与模型不匹配，或音色还在部署中"
    if ("invalidapikey" in text or "incorrect api key" in text
            or "invalid api key" in text or "unauthorized" in text
            or "401" in text):
        return "API Key 无效或没有权限，检查 API 设置和 DASHSCOPE_API_KEY"
    if "throttl" in text or "rate limit" in text or "429" in text:
        return "请求过于频繁，稍后再试"
    if (("voice" in text and any(mark in text for mark in (
            "not exist", "not found", "does not exist", "invalid voice")))
            or "voice_not_found" in text):
        return "选中的音色不存在或已删除，请刷新音色列表后重新选择"
    if "28000000" in text or "string value length" in text:
        return "文本过长，请分段"
    if any(mark in text for mark in (
            "connection refused", "actively refused", "winerror 10061",
            "name or service not known", "getaddrinfo failed")):
        return "无法连接语音服务，检查端点和本地模型服务是否已启动"
    if "timed out" in text or "timeout" in text:
        return "语音服务响应超时，请稍后重试或缩短文本"
    if "expect" in text and "got" in text and ("batch" in text or "segment" in text):
        return "批量合成返回的音频段数与文本段数不一致，请重新预生成"
    if code and message:
        return f"语音服务返回错误（{code}）：{message[:220]}"
    if message:
        return message[:300]
    cleaned = body.strip()
    return cleaned[:300] if cleaned else "语音服务返回了未知错误"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the console for the app's own log
        return

    def handle(self):
        # Aborting a fetch is normal when the user presses Stop. Keep Windows'
        # connection reset exceptions out of the console/log instead of letting
        # socketserver print a full traceback for an expected disconnect.
        try:
            super().handle()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def send_audio(self, file: Path) -> None:
        """Send a WAV file, honouring Range so the player can seek.

        Without `Accept-Ranges: bytes` and a 206 reply the media element treats
        the stream as unseekable and silently ignores `currentTime`.
        """
        data = file.read_bytes()
        size = len(data)
        header = self.headers.get("Range", "") or ""

        if header.startswith("bytes=") and size:
            spec = header[len("bytes="):].split(",")[0].strip()
            first, _, last = spec.partition("-")
            try:
                start = int(first) if first else 0
                end = int(last) if last else size - 1
            except ValueError:
                start, end = 0, size - 1
            start = max(0, min(start, size - 1))
            end = max(start, min(end, size - 1))
            chunk = data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                self.close_connection = True
            return

        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def send_bytes(self, body: bytes, content_type: str, status: int = 200,
                   extra_headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def send_json(self, payload, status: int = 200) -> None:
        self.send_bytes(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status,
        )

    def do_GET(self):  # noqa: N802 - http.server API
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self.send_bytes(UI.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/favicon.ico":
            # The page has no icon; answering keeps the browser console clean.
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/api/voices":
            self.send_json({"voices": available_voices()})
        elif path == "/api/custom-voices":
            self.send_json({"voices": [
                {"name": name, **{k: v for k, v in entry.items() if k != "file"}}
                for name, entry in sorted(load_custom_voices().items())
            ]})
        elif path == "/api/prefs":
            config = load_config()
            ui = config.get("ui")
            self.send_json({"prefs": ui if isinstance(ui, dict) else {}})
        elif path == "/api/model/status":
            self.send_json(model_state())
        elif path == "/api/local-voices":
            if protocol() != "openai":
                self.send_json({"available": False, "voices": []})
                return
            status, data = local_admin_request("/admin/voices")
            self.send_json(data, status if status else 502)
        elif path == "/api/local-settings":
            if protocol() != "openai":
                self.send_json({"available": False, "settings": {}})
                return
            status, data = local_admin_request("/admin/settings")
            if isinstance(data, dict):
                data.setdefault("available", status == 200)
            self.send_json(data, status if status else 502)
        elif path == "/api/config":
            config = load_config()
            key = api_key()
            self.send_json({
                "endpoint": endpoint(),
                "defaultDashscopeEndpoint": DEFAULT_ENDPOINT,
                "defaultOpenaiEndpoint": "http://127.0.0.1:8000/v1/audio/speech",
                "protocol": protocol(),
                "model": str(config.get("model", "")).strip(),
                "rate": configured_rate(),
                "batchCapable": protocol() == "openai",
                "openaiVoices": str(config.get("openaiVoices", "")).strip(),
                "keyPreview": mask_key(key),
                "keySet": bool(key),
                "keySource": "config" if str(config.get("apiKey", "")).strip()
                             else ("env" if os.environ.get("DASHSCOPE_API_KEY", "").strip()
                                   else ("profile" if key else "none")),
            })
        elif path == "/api/history":
            entries = [
                {"id": key, **value}
                for key, value in read_manifest().items()
                if (CACHE_DIR / f"{key}.wav").exists()
            ]
            entries.sort(key=lambda item: item.get("createdAt", 0), reverse=True)
            self.send_json({"entries": entries[:300]})
        elif path.startswith("/api/audio/"):
            audio_id = path.rsplit("/", 1)[-1]
            # The identifier is a digest, so anything else is a bad request and
            # must not be turned into a path.
            if len(audio_id) != 64 or any(c not in "0123456789abcdef" for c in audio_id):
                self.send_json({"error": "invalid id"}, 400)
                return
            file = CACHE_DIR / f"{audio_id}.wav"
            if not file.exists():
                self.send_json({"error": "not found"}, 404)
                return
            self.send_audio(file)
        else:
            self.send_json({"error": "not found"}, 404)

    def handle_custom_voice(self, route: str) -> None:
        """Create or delete a voice for both providers."""
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_json({"error": "请求格式错误"}, 400)
            return

        name = str(payload.get("name", "")).strip()
        if not name:
            self.send_json({"error": "请填音色名字"}, 400)
            return

        voices = load_custom_voices()

        if route.endswith("/delete"):
            entry = voices.pop(name, None)
            if not entry:
                self.send_json({"ok": True, "local": "", "cloud": ""})
                return

            result = {"ok": True, "name": name, "local": "", "cloud": ""}

            # Local half: the service keeps its own copy of the clip, and that
            # copy has to go whether or not the reader is currently in local
            # mode, otherwise the voice lingers in the other mode's list.
            try:
                status, data = local_admin_request("/admin/voices/delete", {"name": name})
                if status != 200:
                    result["local"] = str(data.get("error", "本地删除失败"))
            except Exception as error:  # noqa: BLE001 - reported, not raised
                result["local"] = f"本地服务不可用：{error}"

            try:
                (CUSTOM_DIR / str(entry.get("file", ""))).unlink(missing_ok=True)
            except Exception:  # noqa: BLE001 - a missing file is fine
                pass
            save_custom_voices(voices)

            # Cloud half: the enrolled voice is removed too, so it stops
            # costing quota and does not show up in other apps.
            result["cloud"] = delete_cloud_voice(str(entry.get("cloudVoiceId", "")))

            invalidate_voice_cache()
            self.send_json(result)
            return

        encoded = str(payload.get("audioBase64", "")).strip()
        if encoded.startswith("data:") and "," in encoded:
            encoded = encoded.split(",", 1)[1]
        if not encoded:
            self.send_json({"error": "请上传参考音频"}, 400)
            return

        try:
            raw = base64.b64decode(encoded)
        except Exception as error:  # noqa: BLE001 - the message is the result
            self.send_json({"error": f"音频数据无法解码：{error}"}, 400)
            return

        try:
            prepared = prepare_voice_audio(raw)
            clip = base64.b64decode(prepared["wavBase64"])
            cloud_clip = base64.b64decode(prepared["cloudBase64"])
            total_seconds = float(prepared["totalSeconds"])
            kept_seconds = float(prepared["keptSeconds"])
        except Exception as error:  # noqa: BLE001 - the message is the result
            self.send_json({"error": f"音频处理失败：{error}"}, 400)
            return

        transcript = str(payload.get("transcript", "")).strip()
        if transcript and total_seconds > kept_seconds * 1.05:
            # Keep the same proportion of the text as of the audio, ending on a
            # sentence break so the last words are not cut mid-phrase.
            ratio = kept_seconds / total_seconds
            cut = max(1, int(len(transcript) * ratio))
            head = transcript[:cut]
            for mark in ("。", "！", "？", "\n", ".", "!", "?"):
                position = head.rfind(mark)
                if position > len(head) * 0.4:
                    head = head[: position + 1]
                    break
            transcript = head.strip()

        CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
        file_name = f"{''.join(c for c in name if c.isalnum() or c in '-_')[:40] or 'voice'}.wav"
        (CUSTOM_DIR / file_name).write_bytes(clip)

        result: dict = {"ok": True, "name": name, "local": "", "cloud": ""}

        # Local half: the local service keeps its own copy to build the prompt.
        try:
            status, data = local_admin_request("/admin/voices", {
                "name": name,
                "transcript": transcript,
                "audioBase64": base64.b64encode(clip).decode("ascii"),
            })
            result["local"] = "" if status == 200 else str(data.get("error", "本地保存失败"))
        except Exception as error:  # noqa: BLE001 - reported, not raised
            result["local"] = f"本地服务不可用：{error}"

        # Cloud half: enrollment is separate and can fail on its own.
        entry = voices.get(name, {})
        try:
            voice_id, warning = enroll_cloud_voice(
                name, cloud_clip, transcript, str(payload.get("language", "zh")).lower()
            )
            if voice_id:
                entry["cloudVoiceId"] = voice_id
                result["cloud"] = warning or ""
            else:
                result["cloud"] = warning or "云端登记失败"
        except Exception as error:  # noqa: BLE001 - reported, not raised
            result["cloud"] = f"云端登记失败：{error}"

        entry.update({
            "file": file_name,
            "transcript": transcript,
            # Kept so the local service knows which language the clip speaks.
            "language": str(payload.get("language", "zh")).lower(),
            "seconds": round(kept_seconds, 2),
            "sourceSeconds": round(total_seconds, 1),
        })
        voices[name] = entry
        save_custom_voices(voices)
        invalidate_voice_cache()

        self.send_json(result)

    def speak_batch(self) -> None:
        """Ask the provider for every segment at once and answer with a zip.

        A local model spends longer on one line than the line lasts, so the
        whole document has to be generated together. The provider returns a zip
        with one WAV per segment, in order.
        """
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_json({"error": "请求格式错误"}, 400)
            return

        texts = [str(item).strip() for item in payload.get("texts", [])]
        texts = [text for text in texts if text]
        if not texts:
            self.send_json({"error": "没有可朗读的文本"}, 400)
            return

        voice = str(payload.get("voice", "local"))
        model = str(payload.get("model", ""))
        instruction = str(payload.get("instruction", ""))

        if protocol() == "openai":
            try:
                blob = self.openai_batch(texts, voice, model, instruction)
            except RuntimeError as error:
                self.send_json({"error": str(error)}, 502)
                return
            except Exception as error:  # noqa: BLE001
                self.send_json({"error": f"批量合成失败：{error}"}, 500)
                return
            self.send_bytes(blob, "application/zip")
            return

        self.send_json({"error": "当前接口不支持批量合成"}, 400)

    def openai_batch(self, texts: list[str], voice: str, model: str,
                     instruction: str) -> bytes:
        """Post the whole document to an OpenAI-compatible batch route."""
        import io
        import zipfile

        base = endpoint()
        for suffix in ("/audio/speech", "/speech"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        url = f"{base}/audio/batch"

        body = {"model": model or "tts-1", "input": texts, "voice": voice}
        headers = {"Content-Type": "application/json"}
        key = api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"

        request = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=3600) as response:
                blob = response.read()
        except urllib.error.HTTPError as error:
            raise RuntimeError(explain(error.read().decode("utf-8", "replace"))) from error

        # The provider answers with a zip holding one file per segment; the
        # reader needs them apart so it can play and list them one by one.
        try:
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                names = sorted(name for name in archive.namelist()
                               if not name.endswith("/"))
                parts = [archive.read(name) for name in names]
        except zipfile.BadZipFile as error:
            raise RuntimeError("批量接口没有返回 zip") from error

        if len(parts) != len(texts):
            raise RuntimeError(
                f"批量接口返回了 {len(parts)} 段，期望 {len(texts)} 段"
            )

        # Batch audio enters the same history/cache as single segments, so the
        # pre-generated document is also replayable from the history panel.
        rate = configured_rate()
        for text, part in zip(texts, parts):
            key = segment_cache_key(text, voice, model, instruction, rate)
            remember_audio(key, part, text, voice, model, instruction, rate)

        # The segments are returned as a zip of their own so the reader can
        # unpack them one by one.
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for index, part in enumerate(parts):
                archive.writestr(f"{index:04d}.wav", part)
        return buffer.getvalue()

    def do_POST(self):  # noqa: N802 - http.server API
        route = self.path.split("?", 1)[0]
        if route == "/api/speak-batch":
            self.speak_batch()
            return
        if route == "/api/model/start":
            self.send_json(start_model())
            return

        if route == "/api/model/stop":
            self.send_json(stop_model())
            return

        if route == "/api/shutdown":
            length = int(self.headers.get("Content-Length", "0"))
            payload: dict = {}
            try:
                if length:
                    payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                payload = {}
            self.send_json(shutdown_server(bool(payload.get("alsoModel", True))))
            return

        if route in ("/api/custom-voices", "/api/custom-voices/delete"):
            self.handle_custom_voice(route)
            return

        if route == "/api/prefs":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self.send_json({"error": "请求格式错误"}, 400)
                return
            if not isinstance(payload, dict):
                self.send_json({"error": "格式错误"}, 400)
                return

            config = load_config()
            ui = config.get("ui")
            if not isinstance(ui, dict):
                ui = {}
            # Only known keys are stored, so a stray field cannot grow the file.
            for key in ("voiceId", "voiceModel", "instruction", "instructions",
                        "limit", "playbackRate", "wholeMode"):
                if key in payload:
                    ui[key] = payload[key]
            config["ui"] = ui
            save_config(config)
            self.send_json({"ok": True})
            return

        if route == "/api/pick-folder":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                payload = {}
            initial = str(payload.get("initial") or "").strip()

            # The dialog blocks, so it runs on its own thread and the handler
            # waits for it, keeping the HTTP exchange straightforward.
            holder: dict = {}

            def run_picker() -> None:
                try:
                    holder["path"] = pick_folder(initial)
                except Exception as error:  # noqa: BLE001 - report to the caller
                    holder["error"] = str(error)

            worker = threading.Thread(target=run_picker)
            worker.start()
            worker.join(timeout=300)

            if "error" in holder:
                self.send_json({"error": f"无法打开文件夹选择框：{holder['error']}"}, 500)
                return
            if not worker.is_alive() and "path" not in holder:
                self.send_json({"error": "文件夹选择没有返回结果"}, 500)
                return
            path = holder.get("path", "")
            self.send_json({"path": path, "cancelled": not path})
            return

        if route == "/api/toggle-provider":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                if length:
                    self.rfile.read(length)
            except Exception:  # noqa: BLE001 - the body is optional
                pass

            config = load_config()
            current = str(config.get("protocol", "dashscope")).lower()
            if current == "openai":
                config["protocol"] = "dashscope"
                config.pop("endpoint", None)
                message = "已切到云端 API"
            else:
                config["protocol"] = "openai"
                # A remembered endpoint wins; otherwise the default local one.
                config["endpoint"] = str(
                    config.get("openaiEndpoint")
                    or "http://127.0.0.1:8000/v1/audio/speech"
                )
                message = "已切到本地模型"
            save_config(config)
            invalidate_voice_cache()
            self.send_json({"ok": True, "message": message,
                            "protocol": config["protocol"], "endpoint": endpoint()})
            return

        if route in ("/api/local-voices", "/api/local-voices/delete"):
            if protocol() != "openai":
                self.send_json({"available": False, "voices": []})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self.send_json({"error": "请求格式错误"}, 400)
                return
            target = "/admin/voices/delete" if route.endswith("/delete") else "/admin/voices"
            status, data = local_admin_request(target, payload)
            if status == 200:
                invalidate_voice_cache()
            self.send_json(data, status if status else 502)
            return

        if route == "/api/local-settings":
            if protocol() != "openai":
                self.send_json({"available": False, "settings": {}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self.send_json({"error": "请求格式错误"}, 400)
                return
            status, data = local_admin_request("/admin/settings", payload)
            self.send_json(data, status if status else 502)
            return

        if route == "/api/local-reload":
            if protocol() != "openai":
                self.send_json({"error": "当前不是本地模型模式"}, 400)
                return
            status, data = local_admin_request("/admin/reload", {})
            self.send_json(data, status if status else 502)
            return

        if route == "/api/config":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self.send_json({"error": "请求格式错误"}, 400)
                return

            config = load_config()
            if "endpoint" in payload:
                value = str(payload.get("endpoint") or "").strip()
                if value and not value.lower().startswith(("http://", "https://")):
                    self.send_json({"error": "端点必须以 http:// 或 https:// 开头"}, 400)
                    return
                if value:
                    config["endpoint"] = value
                    # Keep the local endpoint so switching back does not lose it.
                    if str(config.get("protocol", "")).lower() == "openai":
                        config["openaiEndpoint"] = value
                else:
                    config.pop("endpoint", None)
            if "protocol" in payload:
                value = str(payload.get("protocol") or "").strip().lower()
                if value not in PROTOCOLS:
                    self.send_json(
                        {"error": f"协议只能是 {' / '.join(PROTOCOLS)}"}, 400
                    )
                    return
                config["protocol"] = value
            if "openaiVoices" in payload:
                value = str(payload.get("openaiVoices") or "").strip()
                if value:
                    config["openaiVoices"] = value
                else:
                    config.pop("openaiVoices", None)
            if "model" in payload:
                value = str(payload.get("model") or "").strip()
                if value:
                    config["model"] = value
                else:
                    config.pop("model", None)
            if "rate" in payload:
                try:
                    value = float(payload["rate"])
                except (TypeError, ValueError):
                    self.send_json({"error": "语速必须是数字"}, 400)
                    return
                if not RATE_MIN <= value <= RATE_MAX:
                    self.send_json(
                        {"error": f"语速需在 {RATE_MIN} 到 {RATE_MAX} 之间"}, 400
                    )
                    return
                config["rate"] = round(value, 2)
            if payload.get("clearKey"):
                config.pop("apiKey", None)
            elif str(payload.get("apiKey") or "").strip():
                # A blank value keeps the stored key, so the masked preview in
                # the field cannot overwrite it by accident.
                config["apiKey"] = str(payload["apiKey"]).strip()

            save_config(config)
            invalidate_voice_cache()
            self.send_json({"ok": True, "keySet": bool(api_key())})
            return

        if route == "/api/config/test":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                payload = {}
            if protocol() != "openai" and not api_key():
                self.send_json({"ok": False, "error": "未配置 API Key"}, 400)
                return
            try:
                # A one-character line is enough to prove the endpoint, key and
                # model are accepted together.
                if protocol() == "openai":
                    fallback_voice = (local_voices()[0]["id"])
                    fallback_model = str(load_config().get("model", "")).strip() or "tts-1"
                else:
                    fallback_voice = "longanlingxin_v3.1"
                    fallback_model = "qwen-audio-3.1-tts-plus"
                blob, _ = synthesize(
                    str(payload.get("text") or "测试"),
                    str(payload.get("voice") or fallback_voice),
                    str(payload.get("model") or load_config().get("model")
                        or fallback_model),
                    "",
                )
            except Exception as error:  # noqa: BLE001 - the message is the result
                self.send_json({"ok": False, "error": str(error)}, 502)
                return
            self.send_json({"ok": True, "bytes": len(blob)})
            return

        if route == "/api/clear-cache":
            removed = 0
            for file in CACHE_DIR.glob("*.wav"):
                file.unlink(missing_ok=True)
                removed += 1
            with MANIFEST_LOCK:
                MANIFEST.write_text("{}", encoding="utf-8")
            invalidate_voice_cache()
            self.send_json({"removed": removed})
            return
        if route != "/api/speak":
            self.send_json({"error": "not found"}, 404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_json({"error": "请求格式错误"}, 400)
            return

        text = str(payload.get("text", "")).strip()
        if not text:
            self.send_json({"error": "文本为空"}, 400)
            return
        if protocol() != "openai" and not api_key():
            self.send_json({"error": "未配置 API Key"}, 400)
            return

        try:
            default_model = str(load_config().get("model", "")).strip() \
                or "qwen-audio-3.1-tts-plus"
            blob, cache_key = synthesize(
                text,
                str(payload.get("voice", "longanlingxin_v3.1")),
                str(payload.get("model", default_model)),
                str(payload.get("instruction", "")),
            )
        except RuntimeError as error:
            self.send_json({"error": str(error)}, 502)
            return
        except Exception as error:  # noqa: BLE001 - report anything unexpected
            self.send_json({"error": f"合成失败：{error}"}, 500)
            return

        self.send_bytes(blob, "audio/wav", extra_headers={"X-Audio-Id": cache_key})


UI = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>朗读器</title>
<style>
  :root {
    --bg: #14161a; --panel: #1c1f26; --line: #2b3038;
    --text: #e6e8ee; --dim: #9aa3b2; --accent: #6ea8fe;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 15px/1.6 "Segoe UI", "Microsoft YaHei", sans-serif;
  }
  header {
    display: flex; align-items: center; gap: 12px;
    padding: 14px 20px; border-bottom: 1px solid var(--line);
    background: var(--panel); position: sticky; top: 0; z-index: 5;
  }
  header h1 { font-size: 16px; font-weight: 600; margin: 0; }
  header .grow { flex: 1; }
  .badge {
    font-size: 12px; padding: 3px 10px; border-radius: 999px;
    border: 1px solid var(--line); color: var(--dim); white-space: nowrap;
    cursor: pointer; font-family: inherit;
  }
  .badge:hover { filter: brightness(1.25); }
  .badge.local { color: #7ee0a6; border-color: #2f6b47; background: #12301f; }
  .badge.cloud { color: #8fb8ff; border-color: #2f4a6b; background: #121e30; }
  main { display: grid; grid-template-columns: 1fr 320px; gap: 16px; padding: 16px 20px 80px; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px; }
  textarea {
    width: 100%; min-height: 46vh; resize: vertical;
    background: #111318; color: var(--text);
    border: 1px solid var(--line); border-radius: 8px; padding: 12px;
    font: inherit; line-height: 1.7;
  }
  label.block { display: block; margin-bottom: 12px; }
  label.block > span { display: block; color: var(--dim); font-size: 13px; margin-bottom: 5px; }
  input[type=text], select {
    width: 100%; background: #111318; color: var(--text);
    border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font: inherit;
  }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  button {
    background: #262b34; color: var(--text); border: 1px solid var(--line);
    border-radius: 8px; padding: 8px 14px; font: inherit; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #10131a; border-color: var(--accent); font-weight: 600; }
  button:disabled { opacity: .45; cursor: default; }
  .presets button { font-size: 13px; padding: 5px 10px; }
  #bar {
    position: fixed; left: 0; right: 0; bottom: 0;
    display: flex; align-items: center; gap: 12px;
    padding: 12px 20px; background: var(--panel); border-top: 1px solid var(--line);
  }
  #progress { flex: 1; height: 10px; background: #111318; border-radius: 99px; cursor: pointer; position: relative; overflow: visible; }
  #progress:hover { background: #1a2028; }
  #progress > div { height: 100%; width: 0; background: var(--accent); border-radius: 99px; transition: width .12s; pointer-events: none; position: relative; }
  /* The playhead: sits at the end of the filled part, so it marks the exact
     position without needing a second element kept in sync. */
  #progress > div::after {
    content: '';
    position: absolute;
    left: 100%;
    top: 50%;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: #fff;
    border: 2px solid var(--accent);
    box-shadow: 0 0 6px rgba(0, 0, 0, .55);
    transform: translate(-50%, -50%) scale(.85);
    transition: transform .12s ease;
    pointer-events: none;
  }
  #progress:hover > div::after { transform: translate(-50%, -50%) scale(1); }
  #progress:active > div::after { transform: translate(-50%, -50%) scale(1.2); }
  #status { color: var(--dim); font-size: 13px; min-width: 8em; text-align: right; }
  .rate-pick { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--dim); }
  .rate-pick select { width: auto; padding: 4px 6px; font-size: 13px; }
  #segments { max-height: 30vh; overflow: auto; margin-top: 10px; font-size: 13px; color: var(--dim); }
  #segments div {
    padding: 4px 6px; border-bottom: 1px dashed #23272f;
    border-radius: 6px; cursor: pointer;
  }
  #segments div:hover { background: #22262e; color: var(--text); }
  #segments div.on { color: var(--accent); }
  #prepare { display: none; }
  body.batch-capable #prepare { display: inline-block; }
  .panel.wide { margin: 0 20px 90px; }
  #historyList { display: flex; flex-direction: column; gap: 4px; max-height: 34vh; overflow: auto; }
  .hist-row {
    display: flex; align-items: center; gap: 10px;
    padding: 6px 8px; border-radius: 8px; cursor: pointer;
    border: 1px solid transparent;
  }
  .hist-row:hover { background: #22262e; border-color: var(--line); }
  .hist-row.on { border-color: var(--accent); background: #1f2733; }
  .hist-row .play { padding: 2px 10px; border-radius: 6px; }
  .hist-row .time { color: var(--dim); font-size: 12px; min-width: 3.2em; text-align: right; }
  .hist-row .voice { color: var(--accent); font-size: 12px; min-width: 7em; }
  .hist-row .txt { flex: 1; font-size: 13px; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .hint { color: var(--dim); font-size: 12px; margin-top: 6px; }
  .api-settings { margin: 4px 0 10px; border-top: 1px solid var(--line); padding-top: 10px; }
  .api-settings summary {
    cursor: pointer; color: var(--dim); font-size: 13px; user-select: none;
    list-style: none;
  }
  .api-settings summary::-webkit-details-marker { display: none; }
  .api-settings summary::before { content: "▸ "; }
  .api-settings[open] summary::before { content: "▾ "; }
  .api-settings[open] summary { color: var(--text); margin-bottom: 10px; }
  .api-body { display: flex; flex-direction: column; gap: 2px; }
  .settings-section {
    margin-top: 8px; padding-top: 12px; border-top: 1px solid var(--line);
  }
  .settings-section > strong { display: block; font-size: 13px; margin-bottom: 10px; }
  .picker { display: flex; gap: 6px; align-items: center; }
  .inline-check { display: flex; align-items: center; gap: 6px; cursor: pointer; }
  .preset-item { display: inline-flex; align-items: stretch; }
  .preset-item > button:first-child { border-radius: 8px 0 0 8px; }
  .preset-item > .preset-del {
    border-radius: 0 8px 8px 0; padding: 0 6px; margin-left: 1px;
    font-size: 13px; line-height: 1; color: #6f7b8a; border-left: none;
  }
  .preset-item > .preset-del:hover { color: #ff8f8f; background: #2a1c1c; }
  .inline-check input { width: auto; margin: 0; }
  body.whole-mode #limit { opacity: 0.45; pointer-events: none; }
  .picker input { flex: 1; min-width: 0; }
  .picker button { white-space: nowrap; padding: 6px 10px; font-size: 13px; }
  #voiceText {
    width: 100%; background: #111318; color: var(--text);
    border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px;
    font: inherit; resize: vertical;
  }
  #voiceList { display: flex; flex-direction: column; gap: 4px; margin-top: 8px; }
  .voice-row {
    display: flex; align-items: center; gap: 8px;
    padding: 5px 8px; border-radius: 8px; background: #191d24;
    font-size: 13px;
  }
  .voice-row .name { flex: 1; color: var(--accent); }
  .voice-row .meta { color: var(--dim); font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>朗读器</h1>
  <button id="providerBadge" class="badge" type="button" title="点击切换本地模型 / 云端 API">检测中…</button>
  <span class="grow"></span>
  <input type="file" id="file" accept=".txt,.md,text/plain" style="display:none">
  <button id="open">打开文件</button>
</header>

<main>
  <section class="panel">
    <textarea id="text" placeholder="把要朗读的文本粘贴到这里，或点右上角打开一个 .txt / .md 文件"></textarea>
    <div class="row" style="margin-top:10px">
      <button id="split">分段预览</button>
      <button id="prepare">整篇预生成</button>
    </div>
    <div id="segments"></div>
  </section>

  <aside class="panel">
    <label class="block">
      <span>音色</span>
      <select id="voice"></select>
    </label>
    <label class="block">
      <span id="instructionLabel">语气</span>
      <input type="text" id="instruction" value="用气声轻声细语，带颤音，语速偏慢，像在耳边低语。">
    </label>
    <div class="row presets" style="margin-bottom:14px" id="insPresets"></div>
    <label class="block">
      <span>每段最大字数</span>
      <input type="number" id="limit" min="40" max="2000" value="120">
        <label class="block" style="margin-top:6px">
          <span class="inline-check">
            <input type="checkbox" id="wholeMode">
            <span>整段生成（不切分，语气更连贯）</span>
          </span>
          <span class="hint" id="wholeHint">整篇作为一次请求提交；文本越长单次越慢</span>
        </label>
    </label>
    <details class="api-settings">
      <summary>自定义音色</summary>
      <div class="api-body">
        <label class="block">
          <span>音色名字</span>
          <input type="text" id="voiceName" placeholder="例如：低沉男声">
        </label>
        <label class="block">
          <span>参考音频（10 秒左右，wav/mp3）</span>
          <input type="file" id="voiceFile" accept="audio/*">
        </label>
        <label class="block">
          <span>这段音频的逐字文本（可选，填了会更像）</span>
          <textarea id="voiceText" rows="3" placeholder="把音频里说的那句话原样写下来"></textarea>
        </label>
        <div class="row">
          <button id="voiceCreate">创建音色</button>
          <button id="voiceRefresh">刷新列表</button>
        </div>
        <div class="hint" id="voiceStatus"></div>
        <div id="voiceList"></div>
      </div>
    </details>

    <details id="apiSettings" class="api-settings">
      <summary>连接与模型设置</summary>
      <div class="api-body">
        <label class="block">
          <span>接口</span>
          <select id="cfgProtocol">
            <option value="dashscope">阿里云百炼（云端）</option>
            <option value="openai">OpenAI 兼容（本地模型）</option>
          </select>
        </label>
        <label class="block">
          <span>本地模型服务</span>
          <span class="picker">
            <span id="modelState" class="hint" style="flex:1">检测中…</span>
            <button type="button" id="modelStart">启动</button>
            <button type="button" id="modelStop">停止</button>
          </span>
          <span class="hint" id="modelHint">用本页启动的服务可以在这里停止；手动启动的不受影响</span>
        </label>
        <label class="block">
          <span>关闭</span>
          <span class="picker">
            <button type="button" id="modelStopOnly">只关本地模型</button>
            <button type="button" id="appQuit">退出朗读器</button>
          </span>
          <span class="hint">退出会断开页面；本页启动的本地模型一并停止</span>
        </label>
        <label class="block">
          <span>端点</span>
          <input type="text" id="cfgEndpoint" placeholder="留空用该接口的默认地址">
        </label>
        <label class="block" id="localVoicesRow" hidden>
          <span>本地音色（逗号分隔，留空自动探测）</span>
          <input type="text" id="cfgOpenaiVoices" placeholder="alloy, nova">
        </label>
        <label class="block">
          <span>API Key</span>
          <input type="password" id="cfgKey" placeholder="留空则沿用已保存的 Key">
        </label>
        <label class="block">
          <span>模型（可选，留空用音色自带的）</span>
          <input type="text" id="cfgModel" placeholder="qwen-audio-3.1-tts-plus">
        </label>
        <label class="block">
          <span>合成语速（0.5 – 2.0，改后需重新生成）</span>
          <input type="text" id="cfgRate" placeholder="1.0">
        </label>
        <div class="row">
          <button id="cfgSave">保存连接设置</button>
          <button id="cfgTest">测试连接</button>
          <button id="cfgClearKey">清除 Key</button>
        </div>
        <div class="hint" id="cfgStatus"></div>

        <section id="localSettings" class="settings-section" hidden>
          <strong>本地模型参数</strong>
          <label class="block">
            <span>模型目录</span>
            <span class="picker">
              <input type="text" id="localModel" placeholder="选择包含 config.json 的模型文件夹">
              <button type="button" data-pick="localModel">选择…</button>
            </span>
          </label>
          <label class="block">
            <span>参考音频文件夹</span>
            <span class="picker">
              <input type="text" id="localClip" placeholder="选择存放参考音频的文件夹">
              <button type="button" data-pick="localClip">选择…</button>
            </span>
          </label>
          <label class="block">
            <span>批量大小（越大越快，超过 16 可能爆显存）</span>
            <input type="text" id="localBatch" value="16">
          </label>
          <label class="block">
            <span>参考音频时长（秒）</span>
            <input type="text" id="localRefSec" value="10">
          </label>
          <div class="row">
            <button id="localSave">保存设置</button>
            <button id="localReload">重新加载模型</button>
          </div>
        </section>
      </div>
    </details>
  </aside>
</main>

<section class="panel wide">
  <div class="row" style="justify-content:space-between;margin-bottom:10px">
    <strong style="font-size:14px">已生成的语音</strong>
    <span class="row">
      <button id="refreshHist">刷新</button>
      <button id="clearHist">清空缓存</button>
    </span>
  </div>
  <div id="historyList"><div class="hint">还没有生成过语音。点上面的「朗读」后，每一段都会出现在这里。</div></div>
</section>

<div id="bar">
  <button class="primary" id="play">▶ 朗读</button>
  <button id="pause" disabled>暂停</button>
  <button id="stop" disabled>停止</button>
  <label class="rate-pick">
    <span>播放倍速</span>
    <select id="playbackRate">
      <option value="0.75">0.75×</option>
      <option value="1" selected>1×</option>
      <option value="1.25">1.25×</option>
      <option value="1.5">1.5×</option>
      <option value="2">2×</option>
    </select>
  </label>
  <div id="progress"><div></div></div>
  <span id="status">就绪</span>
</div>

<script>
const $ = id => document.getElementById(id);
const elText = $('text'), elVoice = $('voice'), elIns = $('instruction');
const elLimit = $('limit'), elSegs = $('segments');
const elPlay = $('play'), elPause = $('pause'), elStop = $('stop');
const elBar = document.querySelector('#progress > div'), elStatus = $('status');

let segments = [];
let segmentsStale = true;
let stopped = true;
let paused = false;
let pending = new Map();
let currentAudio = null;
let currentPlaybackCancel = null;
let histAudio = null;
let refreshHistTimer = null;
let historyEntries = [];
let preparedUrls = [];
let preparedSignature = '';
// Real durations of segments that have been generated, so the timeline can be
// mapped back to a segment and an offset when the bar is clicked.
const segSeconds = new Map();
let currentOffset = 0;
let playingIndex = -1;
// The clip that is audible right now, whether it came from the segmented run or
// from a history row. The bar needs it because the two paths use separate
// audio elements.
let activeAudio = null;
let activeKind = '';          // 'run' or 'history'
let activeDuration = 0;
let preparedController = null;
let runToken = 0;
let activeProtocol = 'dashscope';

function abortError() {
  return new DOMException('操作已取消', 'AbortError');
}

function isAbort(error) {
  return error?.name === 'AbortError' || String(error?.message || error).includes('操作已取消');
}

function revokeUrl(url) {
  if (url) URL.revokeObjectURL(url);
}

function clearPending() {
  for (const job of pending.values()) {
    job.controller.abort();
    revokeUrl(job.url);
  }
  pending.clear();
}

function clearPreparedUrls() {
  for (const url of preparedUrls) revokeUrl(url);
  preparedUrls = [];
  preparedSignature = '';
}

function abortPrepared() {
  if (preparedController) preparedController.abort();
  preparedController = null;
  const button = $('prepare');
  if (button) button.disabled = false;
}

function resetTimeline() {
  segSeconds.clear();
  currentOffset = 0;
  updateBar();
}

function invalidateAudio() {
  resetTimeline();
  clearPending();
  clearPreparedUrls();
  abortPrepared();
}

function playbackSpeed() {
  return Number(document.getElementById('playbackRate').value || 1);
}

/** Apply a new rate to whatever is playing right now. */
function applyPlaybackRate() {
  const rate = playbackSpeed();
  if (currentAudio) currentAudio.playbackRate = rate;
  if (histAudio) histAudio.playbackRate = rate;
  setStatus(`播放倍速 ${rate}×`);
}

// --- 分段：句末标点优先，超长才退到逗号，最后才按空格切（永不切词） ---------
const SENTENCE = new Set(['。', '！', '？', '…', '.', '!', '?', '\\n']);
const CLAUSE = new Set(['，', '、', '；', ',', ';', '：', ':']);

function splitSentences(text) {
  const out = [];
  let cur = '';
  const chars = Array.from(text);
  for (let i = 0; i < chars.length; i += 1) {
    const c = chars[i];
    cur += c;
    if (!SENTENCE.has(c)) continue;
    if (c === '.') {
      while (i + 1 < chars.length && chars[i + 1] === '.') { cur += chars[++i]; }
      while (i + 1 < chars.length && SENTENCE.has(chars[i + 1]) && chars[i + 1] !== '\\n') { cur += chars[++i]; }
    }
    const s = cur.trim();
    if (s) out.push(s);
    cur = '';
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function splitClauses(text, limit) {
  const out = [];
  let cur = '';
  for (const c of Array.from(text)) {
    cur += c;
    if (CLAUSE.has(c) && Array.from(cur).length >= limit * 0.6) {
      const s = cur.trim();
      if (s) out.push(s);
      cur = '';
    }
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function splitWords(text, limit) {
  const chars = Array.from(text);
  const out = [];
  let i = 0;
  while (i < chars.length) {
    if (chars.length - i <= limit) { out.push(chars.slice(i).join('').trim()); break; }
    let cut = i + limit;
    while (cut > i && !/\\s/.test(chars[cut])) cut -= 1;
    if (cut === i) cut = i + limit; else cut += 1;
    const s = chars.slice(i, cut).join('').trim();
    if (s) out.push(s);
    i = cut;
  }
  return out.filter(Boolean);
}

/** Whether the whole passage goes to the service in one request. */
function wholeMode() {
  return Boolean($('wholeMode')?.checked);
}

/**
 * Turn the textarea into the segments that will be spoken.
 *
 * Whole-passage mode returns a single segment, so the model sees the text as
 * one utterance and keeps the intonation running across sentence boundaries.
 */
function buildSegments(text) {
  const body = String(text || '').trim();
  if (!body) return [];
  if (wholeMode()) return [body];
  return splitText(body, currentLimit());
}

/**
 * Make sure the textarea has been turned into segments.
 *
 * Dragging the bar should work as soon as there is text, without first pressing
 * 分段预览; the segments are built on demand here.
 */
function ensureSegments() {
  const body = elText.value.trim();
  if (!body) {
    setStatus('文本为空');
    return false;
  }
  const stale = $('count')?.dataset?.stale === '1';
  if (!segments.length || stale) {
    segments = buildSegments(body);
    renderSegments();
    const count = $('count');
    if (count) count.dataset.stale = '0';
  }
  return segments.length > 0;
}

function splitText(text, limit) {
  const pieces = [];
  for (const sentence of splitSentences(text)) {
    if (Array.from(sentence).length <= limit) { pieces.push(sentence); continue; }
    for (const clause of splitClauses(sentence, limit)) {
      if (Array.from(clause).length <= limit) pieces.push(clause);
      else pieces.push(...splitWords(clause, Math.max(40, limit - 20)));
    }
  }
  // 相邻过短的片段合并，避免一句一停听感断裂
  const merged = [];
  for (const piece of pieces) {
    const prev = merged[merged.length - 1];
    if (prev !== undefined && (Array.from(piece).length < 24 || Array.from(prev).length < 24)
        && Array.from(prev).length + Array.from(piece).length <= limit) {
      merged[merged.length - 1] = prev + piece;
    } else {
      merged.push(piece);
    }
  }
  return merged;
}

// --- 界面 -------------------------------------------------------------------
function renderSegments() {
  elSegs.innerHTML = '';
  segments.forEach((s, i) => {
    const d = document.createElement('div');
    d.textContent = `[${i + 1}] ${s}`;
    d.dataset.index = i;
    d.title = '点击播放这一段的音频';
    d.addEventListener('click', () => jumpToSegment(i));
    elSegs.appendChild(d);
  });
  $('split').textContent = segments.length ? `分段预览 · ${segments.length} 段` : '分段预览';
}

function markPlaying(index) {
  elSegs.querySelectorAll('div').forEach(d => {
    d.classList.toggle('on', Number(d.dataset.index) === index);
  });
}

function setStatus(text) { elStatus.textContent = text; }

function setProgress(done, total) {
  elBar.style.width = total ? `${(done / total) * 100}%` : '0';
}

function synthesisSignature() {
  const voice = currentVoiceSafely();
  return JSON.stringify({
    text: elText.value.trim(),
    limit: currentLimit(),
    voice,
    instruction: elIns.value,
    protocol: activeProtocol,
  });
}

function refreshVoiceCapability() {
  const voice = currentVoiceSafely();
  const text = $('instructionLabel');
  if (!voice) {
    text.textContent = '语气';
    return;
  }
  text.textContent = voice.instruction
    ? '语气（当前音色支持）'
    : '语气（当前音色不支持，将忽略）';
}

async function loadVoices() {
  const res = await fetch('/api/voices');
  const data = await res.json();
  const previous = currentVoiceSafely();
  elVoice.innerHTML = '';
  for (const v of data.voices) {
    const opt = document.createElement('option');
    opt.value = JSON.stringify({
      id: v.id, model: v.model, instruction: Boolean(v.instruction),
    });
    opt.textContent = v.label;
    opt.title = v.instruction ? '支持语气描述' : '不支持语气描述';
    elVoice.appendChild(opt);
  }
  const keep = previous && data.voices.find(v =>
    v.id === previous.id && v.model === previous.model);
  if (keep) {
    elVoice.value = JSON.stringify({
      id: keep.id, model: keep.model, instruction: Boolean(keep.instruction),
    });
  } else {
    const cloned = data.voices.find(v => v.label.includes('克隆'));
    if (cloned) {
      elVoice.value = JSON.stringify({
        id: cloned.id, model: cloned.model, instruction: Boolean(cloned.instruction),
      });
    }
  }
  applySavedVoice();
  refreshVoiceCapability();
}

function currentVoice() { return JSON.parse(elVoice.value); }
function currentLimit() {
  return Math.min(2000, Math.max(40, parseInt(elLimit.value, 10) || 120));
}

function fetchSegment(index) {
  if (pending.has(index)) return pending.get(index).promise;
  if (!segments[index]) return Promise.reject(new Error('分段不存在'));
  const voice = currentVoiceSafely();
  if (!voice) return Promise.reject(new Error('请先选择音色'));
  const controller = new AbortController();
  const job = { controller, url: '', promise: null };
  job.promise = fetch('/api/speak', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal: controller.signal,
    body: JSON.stringify({
      text: segments[index],
      voice: voice.id,
      model: voice.model,
      instruction: elIns.value,
    }),
  }).then(async res => {
    if (!res.ok) {
      const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    const id = res.headers.get('X-Audio-Id') || '';
    const url = URL.createObjectURL(await res.blob());
    if (controller.signal.aborted) {
      revokeUrl(url);
      throw abortError();
    }
    job.url = url;
    return { url, id, job, index };
  }).catch(error => {
    if (pending.get(index) === job) pending.delete(index);
    throw error;
  });
  pending.set(index, job);
  return job.promise;
}

function prefetch(from, window = 2) {
  for (let i = from; i < Math.min(segments.length, from + window); i += 1) {
    fetchSegment(i).catch(error => {
      if (!isAbort(error)) setStatus(String(error.message || error));
    });
  }
}

function releaseSegment(segment) {
  if (!segment?.job) return;
  if (pending.get(segment.index) === segment.job) pending.delete(segment.index);
  revokeUrl(segment.job.url);
  segment.job.url = '';
}

/** Seconds of audio for one segment: measured if known, estimated otherwise. */
function segmentSeconds(index) {
  if (segSeconds.has(index)) return segSeconds.get(index);
  const chars = Array.from(segments[index] || '').length;
  return Math.max(1.5, chars / 4.5);
}

function timelineTotal() {
  let total = 0;
  for (let i = 0; i < segments.length; i += 1) total += segmentSeconds(i);
  return total;
}

/** How far into the whole passage playback currently sits. */
function elapsedSeconds() {
  if (!segments.length) return 0;
  let sum = 0;
  for (let i = 0; i < playingIndex && i < segments.length; i += 1) {
    sum += segmentSeconds(i);
  }
  return sum + currentOffset;
}

/** Map a time in the whole passage to a segment and an offset inside it. */
function segmentAt(seconds) {
  let acc = 0;
  for (let i = 0; i < segments.length; i += 1) {
    const span = segmentSeconds(i);
    if (seconds < acc + span) return { index: i, offset: Math.max(0, seconds - acc) };
    acc += span;
  }
  return { index: Math.max(0, segments.length - 1), offset: 0 };
}

function updateBar() {
  if (activeKind === 'history') {
    // A single clip: the bar is just its own playhead.
    elBar.style.width = activeDuration
      ? `${Math.min(100, (currentOffset / activeDuration) * 100)}%`
      : '0';
    return;
  }
  const total = timelineTotal();
  elBar.style.width = total ? `${Math.min(100, (elapsedSeconds() / total) * 100)}%` : '0';
}

/**
 * Jump to a position in the whole passage.
 *
 * Inside the segment that is already loaded the player can seek directly, which
 * is instant. Across segments the run has to restart at the target one, because
 * each segment is its own audio element.
 */
async function seekTo(seconds) {
  if (activeKind === 'history') {
    if (!activeAudio) return;
    try {
      activeAudio.currentTime = Math.max(0, Math.min(seconds, activeDuration || seconds));
      currentOffset = activeAudio.currentTime;
      updateBar();
    } catch { /* not seekable yet */ }
    return;
  }
  if (!segments.length) return;
  const target = segmentAt(Math.max(0, Math.min(seconds, timelineTotal())));

  if (target.index === playingIndex && currentAudio) {
    try {
      currentAudio.currentTime = target.offset;
      currentOffset = target.offset;
      updateBar();
      return;
    } catch { /* not seekable yet; fall through to a restart */ }
  }

  stop(false);
  currentOffset = target.offset;
  await run(target.index);
}

function playUrl(url, index) {
  return new Promise((resolve, reject) => {
    const audio = new Audio(url);
    let settled = false;
    const finish = (error) => {
      if (settled) return;
      settled = true;
      audio.onended = null;
      audio.onerror = null;
      if (currentAudio === audio) currentAudio = null;
      if (currentPlaybackCancel === cancel) currentPlaybackCancel = null;
      try {
        audio.pause();
        audio.removeAttribute('src');
        audio.load();
      } catch { /* already detached */ }
      if (error) reject(error); else resolve();
    };
    const cancel = () => finish();
    audio.preservesPitch = true;
    audio.playbackRate = playbackSpeed();
    currentAudio = audio;
    currentPlaybackCancel = cancel;
    activeAudio = audio;
    activeKind = 'run';
    activeDuration = 0;
    if (typeof index === 'number') {
      audio.onloadedmetadata = () => {
        if (Number.isFinite(audio.duration) && audio.duration > 0) {
          activeDuration = audio.duration;
          segSeconds.set(index, audio.duration);
          updateBar();
        }
      };
      audio.ontimeupdate = () => {
        currentOffset = audio.currentTime;
        updateBar();
      };
    }
    audio.onended = () => finish();
    audio.onerror = () => finish(new Error('音频播放失败'));
    // A replay stops the reading, which aborts the pending play() call. That is
    // an expected interruption, not a failure, so it ends the segment quietly.
    audio.play().catch(error => {
      const message = String(error?.message || error);
      if (error?.name === 'AbortError' || message.includes('interrupted')) finish();
      else finish(error);
    });
    if (paused) audio.pause();
  });
}

/**
 * Ask the provider for every segment at once.
 *
 * The local model is slower than real time on a single line, so the document
 * has to be generated in one pass before it can be played back.
 */
async function prepareAll() {
  const text = elText.value.trim();
  if (!text) { setStatus('文本为空'); return; }

  invalidateAudio();
  segments = buildSegments(text);
  segmentsStale = false;
  renderSegments();

  const voice = currentVoiceSafely();
  if (!voice) { setStatus('请先选择音色'); return; }
  const signature = synthesisSignature();
  preparedController = new AbortController();
  const signal = preparedController.signal;
  const prepareButton = $('prepare');
  prepareButton.disabled = true;
  setStatus(`正在生成 ${segments.length} 段…`);
  const started = Date.now();

  try {
    const res = await fetch('/api/speak-batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal,
      body: JSON.stringify({
        texts: segments,
        voice: voice.id,
        model: voice.model,
        instruction: elIns.value,
      }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
      throw new Error(data.error || `HTTP ${res.status}`);
    }

    const urls = await splitZip(await res.blob());
    if (signal.aborted) {
      urls.forEach(revokeUrl);
      throw abortError();
    }
    clearPreparedUrls();
    preparedUrls = urls;
    preparedSignature = signature;
    await refreshHistory();
    setStatus(`已生成 ${preparedUrls.length} 段，用时 ${((Date.now() - started) / 1000).toFixed(0)} 秒`);
  } catch (error) {
    if (!isAbort(error)) setStatus(String(error.message || error));
  } finally {
    if (preparedController?.signal === signal) preparedController = null;
    if (!preparedController) prepareButton.disabled = false;
  }
}

/** Split a zip of WAV files into object URLs. */
async function splitZip(blob) {
  const buffer = await blob.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);

  // The archive is written without compression on the reader side, so the
  // sizes can be read straight from the local file headers.
  const parts = [];
  let offset = 0;
  while (offset + 30 <= bytes.length && view.getUint32(offset, true) === 0x04034b50) {
    const method = view.getUint16(offset + 8, true);
    const compressed = view.getUint32(offset + 18, true);
    const nameLength = view.getUint16(offset + 26, true);
    const extraLength = view.getUint16(offset + 28, true);
    const nameStart = offset + 30;
    const dataStart = nameStart + nameLength + extraLength;

    let data;
    if (method === 0) {
      data = bytes.slice(dataStart, dataStart + compressed);
    } else {
      const stream = new Blob([bytes.slice(dataStart, dataStart + compressed)])
        .stream().pipeThrough(new DecompressionStream('deflate-raw'));
      data = new Uint8Array(await new Response(stream).arrayBuffer());
    }
    parts.push(data);
    offset = dataStart + compressed;
  }

  return parts.map(data => URL.createObjectURL(new Blob([data], { type: 'audio/wav' })));
}

async function run(fromIndex) {
  const token = ++runToken;
  stopped = false;
  paused = false;
  elPlay.disabled = true;
  elPause.disabled = false;
  elStop.disabled = false;
  elPause.textContent = '暂停';
  const preparedValid = preparedUrls.length === segments.length
    && preparedSignature === synthesisSignature();
  if (preparedUrls.length && !preparedValid) clearPreparedUrls();
  if (!preparedValid) prefetch(fromIndex, 2);
  let failure = '';

  for (let i = fromIndex; i < segments.length; i += 1) {
    if (stopped || token !== runToken) break;
    playingIndex = i;
    markPlaying(i);
    setStatus(`第 ${i + 1}/${segments.length} 段`);
    // Each segment starts at its own zero, so the bar advances by whole
    // segments and then moves smoothly inside the current one.
    currentOffset = 0;
    updateBar();
    let fetched = null;
    try {
      let url;
      if (preparedValid && preparedUrls[i]) {
        // The whole document was generated in one pass already.
        url = preparedUrls[i];
      } else {
        prefetch(i + 1, 2);
        fetched = await fetchSegment(i);
        url = fetched.url;
      }
      if (stopped || token !== runToken) {
        if (fetched) releaseSegment(fetched);
        break;
      }
      await playUrl(url, i);
      if (fetched) releaseSegment(fetched);
      queueRefresh();
    } catch (error) {
      if (fetched) releaseSegment(fetched);
      if (isAbort(error) || stopped || token !== runToken) break;
      // The reason is kept until the loop ends; reporting it here would be
      // overwritten by the completion message below.
      failure = String(error.message || error);
      break;
    }
  }

  if (token !== runToken) return;
  elPlay.disabled = false;
  elPause.disabled = true;
  elStop.disabled = true;
  markPlaying(-1);
  if (failure) {
    setStatus(failure);
  } else if (!stopped) {
    setProgress(segments.length, segments.length);
    setStatus('完成');
  }
}

function stop(announce = true) {
  currentOffset = 0;
  playingIndex = -1;
  if (activeKind === 'run') {
    activeAudio = null;
    activeKind = '';
    activeDuration = 0;
  }
  updateBar();
  runToken += 1;
  stopped = true;
  paused = false;
  if (currentPlaybackCancel) currentPlaybackCancel();
  if (currentAudio) { currentAudio.pause(); currentAudio = null; }
  if (histAudio) { histAudio.pause(); histAudio = null; markHistRow(''); }
  clearPending();
  abortPrepared();
  elPlay.disabled = false;
  elPause.disabled = true;
  elStop.disabled = true;
  if (announce) setStatus('已停止');
}

// --- 已生成的语音 -----------------------------------------------------------

/**
 * Play the audio for one preview segment.
 *
 * The generated list is keyed by the exact text it was made from, so a segment
 * that was already read is found by its text; otherwise it is synthesized now
 * and appears in the list straight away.
 */
async function jumpToSegment(index) {
  const text = segments[index];
  if (!text) return;
  const voice = currentVoiceSafely();
  if (!voice) return;
  stop();

  const known = historyEntries.find(entry =>
    entry.text === text && entry.voice === voice.id)
    || historyEntries.find(entry => entry.text === text);

  if (known) {
    markHistRow(known.id);
    const row = document.querySelector(`.hist-row[data-id="${known.id}"]`);
    if (row) row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    playHistory(known);
    return;
  }

  setStatus(`第 ${index + 1} 段尚未生成，正在合成…`);
  try {
    const segment = await fetchSegment(index);
    await refreshHistory();
    const entry = historyEntries.find(item => item.id === segment.id);
    if (entry) {
      releaseSegment(segment);
      markHistRow(entry.id);
      const row = document.querySelector(`.hist-row[data-id="${entry.id}"]`);
      if (row) row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      playHistory(entry);
    } else {
      if (histAudio) { histAudio.pause(); histAudio = null; }
      histAudio = new Audio(segment.url);
      // History clips feed the same bar, so seeking works while one plays.
      activeAudio = histAudio;
      activeKind = 'history';
      activeDuration = 0;
      currentOffset = 0;
      histAudio.onloadedmetadata = () => {
        if (Number.isFinite(histAudio.duration)) {
          activeDuration = histAudio.duration;
          updateBar();
        }
      };
      histAudio.ontimeupdate = () => {
        currentOffset = histAudio.currentTime;
        updateBar();
      };
      histAudio.onended = () => {
        releaseSegment(segment);
        markHistRow('');
        setStatus('就绪');
      };
      histAudio.play().catch(error => {
        releaseSegment(segment);
        setStatus(String(error.message || error));
      });
      setStatus(`回放第 ${index + 1} 段`);
    }
  } catch (error) {
    setStatus(String(error.message || error));
  }
}
function voiceLabel(voiceId) {
  const option = Array.from(elVoice.options).find(o => {
    try { return JSON.parse(o.value).id === voiceId; } catch { return false; }
  });
  return option ? option.textContent : voiceId;
}

function formatTime(seconds) {
  const total = Math.max(0, Math.round(Number(seconds) || 0));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}

function markHistRow(id) {
  document.querySelectorAll('.hist-row').forEach(row => {
    row.classList.toggle('on', row.dataset.id === id);
  });
}

function playHistory(entry) {
  // A replay supersedes the running reading, so stop it first.
  stop();
  if (histAudio) { histAudio.pause(); histAudio = null; }
  histAudio = new Audio(`/api/audio/${entry.id}`);
  histAudio.preservesPitch = true;
  histAudio.playbackRate = playbackSpeed();

  // Feed the shared bar so the clip can be scrubbed while it plays. The entry
  // knows its own length, which is enough before the media metadata arrives.
  activeAudio = histAudio;
  activeKind = "history";
  activeDuration = Number(entry.seconds) || 0;
  currentOffset = 0;
  histAudio.onloadedmetadata = () => {
    if (Number.isFinite(histAudio.duration) && histAudio.duration > 0) {
      activeDuration = histAudio.duration;
    }
    updateBar();
  };
  histAudio.ontimeupdate = () => {
    currentOffset = histAudio.currentTime;
    updateBar();
  };
  updateBar();

  histAudio.play().catch(error => setStatus(String(error.message || error)));
  markHistRow(entry.id);
  setStatus(`回放：${formatTime(entry.seconds)}`);
  histAudio.onended = () => {
    markHistRow("");
    activeAudio = null;
    activeKind = "";
    activeDuration = 0;
    currentOffset = 0;
    updateBar();
    setStatus("就绪");
  };
}

function renderHistory(entries) {
  historyEntries = entries;
  const list = $('historyList');
  list.innerHTML = '';
  if (!entries.length) {
    list.innerHTML = '<div class="hint">还没有生成过语音。点上面的「朗读」后，每一段都会出现在这里。</div>';
    return;
  }
  for (const entry of entries) {
    const row = document.createElement('div');
    row.className = 'hist-row';
    row.dataset.id = entry.id;
    row.title = entry.text;

    const play = document.createElement('button');
    play.className = 'play';
    play.type = 'button';
    play.textContent = '▶';

    const time = document.createElement('span');
    time.className = 'time';
    time.textContent = formatTime(entry.seconds);

    const voice = document.createElement('span');
    voice.className = 'voice';
    voice.textContent = voiceLabel(entry.voice);

    const text = document.createElement('span');
    text.className = 'txt';
    text.textContent = entry.text;

    row.append(play, time, voice, text);
    row.addEventListener('click', () => playHistory(entry));
    list.appendChild(row);
  }
}

async function refreshHistory() {
  try {
    const res = await fetch('/api/history');
    const data = await res.json();
    renderHistory(data.entries || []);
  } catch { /* a transient failure just leaves the list as it was */ }
}

function queueRefresh() {
  // Several segments can land at once; one refresh per burst is enough.
  if (refreshHistTimer) return;
  refreshHistTimer = setTimeout(() => { refreshHistTimer = null; refreshHistory(); }, 400);
}

$('refreshHist').addEventListener('click', refreshHistory);
$('clearHist').addEventListener('click', async () => {
  stop(false);
  await fetch('/api/clear-cache', { method: 'POST' });
  invalidateAudio();
  refreshHistory();
  setStatus('缓存已清空');
});

// --- 事件 -------------------------------------------------------------------
elPlay.addEventListener('click', () => {
  const text = elText.value.trim();
  if (!text) { setStatus('文本为空'); return; }
  if (!segments.length || segmentsStale) {
    invalidateAudio();
    segments = buildSegments(text);
    segmentsStale = false;
    renderSegments();
  }
  clearPending();
  elBar.style.width = '0';
  // An unhandled rejection would leave the page with no message at all.
  run(0).catch(error => setStatus(String(error.message || error)));
});

elPause.addEventListener('click', () => {
  if (!currentAudio) return;
  paused = !paused;
  if (paused) currentAudio.pause(); else currentAudio.play();
  elPause.textContent = paused ? '继续' : '暂停';
  setStatus(paused ? '已暂停' : '播放中');
});

elStop.addEventListener('click', () => stop());

$('prepare').addEventListener('click', () => {
  stop();
  void prepareAll();
});
$('split').addEventListener('click', () => {
  const text = elText.value.trim();
  if (!text) return;
  stop();
  invalidateAudio();
  segments = buildSegments(text);
  segmentsStale = false;
  renderSegments();
  setStatus(`已分 ${segments.length} 段`);
});

function markSegmentsStale() {
  segmentsStale = true;
  stop(false);
  invalidateAudio();
  $('split').textContent = '分段预览';
}

elText.addEventListener('input', markSegmentsStale);
elLimit.addEventListener('input', markSegmentsStale);

$('wholeMode').addEventListener('change', () => {
  // The old segmentation no longer applies, and the length field is moot.
  document.body.classList.toggle('whole-mode', wholeMode());
  markSegmentsStale();
  savePrefs();
  const hint = $('wholeHint');
  if (wholeMode()) {
    const chars = Array.from(elText.value.trim()).length;
    const perSecond = 4.5;                      // rough speaking rate
    const minutes = chars / perSecond / 60;
    hint.textContent = chars
      ? `整篇 ${chars} 字，预计 ${minutes.toFixed(1)} 分钟音频，一次请求完成`
      : '整篇作为一次请求提交；文本越长单次越慢';
  } else {
    hint.textContent = '整篇作为一次请求提交；文本越长单次越慢';
  }
});
elVoice.addEventListener('change', () => {
  stop(false);
  clearPending();
  clearPreparedUrls();
  refreshVoiceCapability();
});
elIns.addEventListener('input', () => {
  stop(false);
  clearPending();
  clearPreparedUrls();
});

document.querySelectorAll('.presets button').forEach(btn => {
  btn.addEventListener('click', () => { elIns.value = btn.dataset.ins; });
});

$('open').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  elText.value = await file.text();
  markSegmentsStale();
  setStatus(`已载入 ${file.name}`);
});

// --- API 设置 ---------------------------------------------------------------
function syncProtocolFields() {
  const local = $('cfgProtocol').value === 'openai';
  $('localVoicesRow').hidden = !local;
  $('localSettings').hidden = !local;
  // A key is optional locally, and the copy changes with the protocol.
  $('cfgKey').placeholder = local
    ? '本地模型通常不需要 Key（留空即可）'
    : ($('cfgKey').dataset.saved === '1' ? $('cfgKey').dataset.preview : '未配置，填入 sk- 开头的 Key');
}

/**
 * Show where the audio comes from.
 *
 * A local model and the cloud API behave differently, so the active one has to
 * be visible without opening the settings.
 */
function showProvider(protocol, endpoint) {
  const badge = $('providerBadge');
  let host = '';
  try {
    host = new URL(endpoint).host;
  } catch {
    host = endpoint || '';
  }

  if (protocol === 'openai') {
    const isLocalHost = /^(127\.|localhost|0\.0\.0\.0|\[::1\])/.test(host);
    badge.textContent = isLocalHost ? `本地模型 · ${host}` : `兼容接口 · ${host}`;
    badge.className = 'badge local';
    badge.title = isLocalHost
      ? '当前使用本机模型，建议用「整篇预生成」'
      : '当前使用 OpenAI 兼容接口';
  } else {
    badge.textContent = '云端 API · 百炼';
    badge.className = 'badge cloud';
    badge.title = '当前使用阿里云百炼语音合成';
  }
}

async function loadConfig() {
  const res = await fetch('/api/config');
  const cfg = await res.json();
  activeProtocol = cfg.protocol || 'dashscope';
  $('cfgProtocol').value = cfg.protocol || 'dashscope';
  const isDefaultEndpoint = cfg.endpoint === cfg.defaultDashscopeEndpoint
    || cfg.endpoint === cfg.defaultOpenaiEndpoint;
  $('cfgEndpoint').value = isDefaultEndpoint ? '' : cfg.endpoint;
  $('cfgEndpoint').placeholder = $('cfgProtocol').value === 'openai'
    ? cfg.defaultOpenaiEndpoint
    : cfg.defaultDashscopeEndpoint;
  $('cfgOpenaiVoices').value = cfg.openaiVoices || '';
  syncProtocolFields();
  $('cfgModel').value = cfg.model || '';
  $('cfgRate').value = String(cfg.rate ?? 1);
  $('cfgKey').value = '';
  $('cfgKey').dataset.saved = cfg.keySet ? '1' : '0';
  $('cfgKey').dataset.preview = `已保存：${cfg.keyPreview}（留空不改）`;
  $('cfgKey').placeholder = cfg.keySet
    ? $('cfgKey').dataset.preview
    : '未配置，填入 sk- 开头的 Key';
  syncProtocolFields();
  // A provider that can generate a whole document in one pass gets the
  // extra button, because that is the only way it is usable.
  document.body.classList.toggle('batch-capable', Boolean(cfg.batchCapable));
  showProvider(cfg.protocol, cfg.endpoint);
  const source = {
    config: '本页保存', env: '环境变量', profile: '环境变量', none: '无',
  }[cfg.keySource] || cfg.keySource;
  $('cfgKey').title = cfg.keySet
    ? `API Key 来源：${source}`
    : '未找到 API Key';
  return cfg;
}

async function saveConfig() {
  const body = {
    protocol: $('cfgProtocol').value,
    endpoint: $('cfgEndpoint').value.trim(),
    model: $('cfgModel').value.trim(),
    apiKey: $('cfgKey').value.trim(),
    rate: Number($('cfgRate').value || 1),
    openaiVoices: $('cfgOpenaiVoices').value.trim(),
  };
  const res = await fetch('/api/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) { $('cfgStatus').textContent = data.error || '保存失败'; return; }
  $('cfgStatus').textContent = '已保存';
  // A new rate makes the prefetched audio obsolete.
  stop(false);
  invalidateAudio();
  await loadConfig();
  await loadVoices();
  if (activeProtocol === 'openai') await loadLocalSettings();
}

async function testConfig() {
  $('cfgStatus').textContent = '正在测试…';
  await saveConfig();
  const voice = currentVoice();
  const res = await fetch('/api/config/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ voice: voice.id, model: voice.model }),
  });
  const data = await res.json();
  $('cfgStatus').textContent = data.ok
    ? `连接正常（返回 ${data.bytes} 字节音频）`
    : `失败：${data.error}`;
}

async function clearKey() {
  await fetch('/api/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ clearKey: true }),
  });
  $('cfgStatus').textContent = '已清除保存的 Key（会回退到环境变量）';
  await loadConfig();
}

$('cfgProtocol').addEventListener('change', async () => {
  // Switching protocol changes what the other fields mean, so clear the
  // endpoint and reload the voices from the new source.
  $('cfgEndpoint').value = '';
  syncProtocolFields();
  await saveConfig();
  await loadVoices();
});
$('providerBadge').addEventListener('click', async () => {
  const badge = $('providerBadge');
  const previous = badge.textContent;
  badge.textContent = '切换中…';
  try {
    const res = await fetch('/api/toggle-provider', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    // The voice list and the panel both depend on the provider.
    stop(false);
    invalidateAudio();
    await loadConfig();
    await loadVoices();
    if (activeProtocol === 'openai') await loadLocalSettings();
    setStatus(data.message || '已切换');
  } catch (error) {
    badge.textContent = previous;
    setStatus(String(error.message || error));
  }
});

// --- 自定义语气预设 ---------------------------------------------------------
const DEFAULT_INSTRUCTION_PRESETS = [
  { name: '平读', text: '' },
  { name: '气声', text: '用气声轻声细语，带颤音，语速偏慢，像在耳边低语。' },
  { name: '欢快', text: '语调轻快上扬，节奏明快，情绪明亮。' },
  { name: '庄重', text: '声音沉稳有力，语速适中，庄重克制。' },
];

let instructionPresets = DEFAULT_INSTRUCTION_PRESETS.map(p => ({ ...p }));

function renderInstructionPresets() {
  const box = $('insPresets');
  if (!box) return;
  box.innerHTML = '';

  instructionPresets.forEach((preset, index) => {
    const wrap = document.createElement('span');
    wrap.className = 'preset-item';

    const use = document.createElement('button');
    use.type = 'button';
    use.textContent = preset.name;
    use.title = preset.text || '（无语气，模型默认）';
    use.addEventListener('click', () => {
      elIns.value = preset.text;
      savePrefs();
      setStatus(`已应用语气「${preset.name}」`);
    });

    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'preset-del';
    remove.textContent = '×';
    remove.title = `删除语气「${preset.name}」`;
    remove.addEventListener('click', (event) => {
      event.stopPropagation();
      instructionPresets.splice(index, 1);
      renderInstructionPresets();
      void persistInstructionPresets();
      setStatus(`已删除语气「${preset.name}」`);
    });

    wrap.append(use, remove);
    box.appendChild(wrap);
  });

  const add = document.createElement('button');
  add.type = 'button';
  add.id = 'insAdd';
  add.textContent = '＋ 存为预设';
  add.title = '把输入框里的语气描述存成一个按钮';
  add.addEventListener('click', addInstructionPreset);
  box.appendChild(add);
}

function addInstructionPreset() {
  const text = elIns.value.trim();
  if (!text) {
    setStatus('先在输入框里写好语气描述');
    return;
  }
  // Default the name to the first few characters, so it is one Enter away.
  const suggested = text.length > 8 ? `${text.slice(0, 8)}…` : text;
  const input = window.prompt('给这个语气起个名字', suggested);
  if (input === null) return;
  const name = input.trim();
  if (!name) return;

  const existing = instructionPresets.findIndex(p => p.name === name);
  if (existing >= 0) instructionPresets[existing].text = text;
  else instructionPresets.push({ name, text });

  renderInstructionPresets();
  void persistInstructionPresets();
  setStatus(`已保存语气「${name}」`);
}

async function persistInstructionPresets() {
  try {
    await fetch('/api/prefs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ instructions: instructionPresets }),
    });
  } catch (error) {
    console.warn('[presets] 保存失败:', error?.message || error);
  }
}

// --- 本地模型服务开关 -------------------------------------------------------
let modelPollTimer = null;

async function refreshModelState() {
  const label = $('modelState');
  try {
    const res = await fetch('/api/model/status');
    const data = await res.json();

    if (data.running) {
      label.textContent = data.managed
        ? `运行中 · 本页启动（pid ${data.pid}）`
        : '运行中 · 外部启动';
      label.style.color = '#7ee0a6';
    } else if (data.managed) {
      label.textContent = '加载中…';
      label.style.color = '#ffd479';
    } else {
      label.textContent = '未启动';
      label.style.color = '';
    }

    $('modelStart').disabled = data.running || data.managed;
    $('modelStop').disabled = !data.managed;

    if (!data.pythonExists) {
      $('modelHint').textContent = `找不到 Python：${data.python}`;
    } else if (!data.scriptExists) {
      $('modelHint').textContent = '找不到 local_tts_server.py';
    } else {
      $('modelHint').textContent = '用本页启动的服务可以在这里停止；手动启动的不受影响';
    }

    // Keep polling while it is loading, so the state flips by itself.
    clearTimeout(modelPollTimer);
    if (data.managed && !data.running) {
      modelPollTimer = setTimeout(refreshModelState, 2500);
    }
  } catch (error) {
    label.textContent = '状态未知';
    label.style.color = '#ff8f8f';
  }
}

$('modelStart').addEventListener('click', async () => {
  $('modelStart').disabled = true;
  $('modelState').textContent = '正在启动…';
  $('modelState').style.color = '#ffd479';
  try {
    const res = await fetch('/api/model/start', { method: 'POST' });
    const data = await res.json();
    if (!res.ok || data.ok === false) throw new Error(data.error || `HTTP ${res.status}`);
    setStatus(data.message || '已开始加载');
  } catch (error) {
    setStatus(String(error.message || error));
  } finally {
    refreshModelState();
  }
});

$('appQuit').addEventListener('click', async () => {
  const ok = window.confirm(
    `退出朗读器？\n\n页面会断开，需要重新双击「朗读器.bat」才能再次打开。\n由本页启动的本地模型会一起停止。`
  );
  if (!ok) return;

  $('appQuit').disabled = true;
  $('appQuit').textContent = '正在退出…';
  try {
    await fetch('/api/shutdown', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ alsoModel: true }),
    });
  } catch { /* the server is going away; the reply may not arrive */ }

  // The page can no longer reach anything, so report the outcome here.
  document.body.innerHTML = [
    '<div style="display:flex;align-items:center;justify-content:center;',
    'height:100vh;color:#8b97a8;font:16px/1.6 sans-serif;',
    'text-align:center;flex-direction:column;gap:12px">',
    '<div style="font-size:20px;color:#7ee0a6">朗读器已退出</div>',
    '<div>可以关闭这个窗口了</div>',
    '<div style="font-size:13px;color:#5d6875">',
    '重新启动：双击项目目录里的「朗读器.bat」</div></div>',
  ].join('');
});


$('modelStopOnly').addEventListener('click', async () => {
  $('modelStopOnly').disabled = true;
  try {
    const res = await fetch('/api/model/stop', { method: 'POST' });
    const data = await res.json();
    if (!res.ok || data.ok === false) throw new Error(data.error || `HTTP ${res.status}`);
    setStatus(data.message || '本地模型已停止');
  } catch (error) {
    setStatus(String(error.message || error));
  } finally {
    $('modelStopOnly').disabled = false;
    refreshModelState();
  }
});

$('modelStop').addEventListener('click', async () => {
  $('modelStop').disabled = true;
  try {
    const res = await fetch('/api/model/stop', { method: 'POST' });
    const data = await res.json();
    if (!res.ok || data.ok === false) throw new Error(data.error || `HTTP ${res.status}`);
    setStatus(data.message || '已停止');
  } catch (error) {
    setStatus(String(error.message || error));
  } finally {
    refreshModelState();
  }
});

// --- 进度条拖动定位 ---------------------------------------------------------
(function wireSeek() {
  const bar = $('progress');
  if (!bar) return;
  let dragging = false;

  const ratioAt = (event) => {
    const rect = bar.getBoundingClientRect();
    return Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  };

  // Preview while dragging; the jump itself waits for release so a long
  // cross-segment seek is not started and abandoned repeatedly.
  const totalAt = () => (activeKind === 'history' ? activeDuration : timelineTotal());

  const preview = (event) => {
    const total = totalAt();
    if (!total) return;
    const ratio = ratioAt(event);
    elBar.style.width = `${ratio * 100}%`;
    const seconds = ratio * total;
    const clock = `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
    if (activeKind === 'history') {
      setStatus(`回放 ${clock}`);
    } else {
      const target = segmentAt(seconds);
      setStatus(`${clock} · 第 ${target.index + 1}/${segments.length} 段`);
    }
  };

  bar.addEventListener('pointerdown', (event) => {
    // A history clip needs no segmentation; the segmented run builds it now.
    if (activeKind !== 'history' && !ensureSegments()) return;
    if (activeKind === 'history' && !activeAudio) return;
    dragging = true;
    try { bar.setPointerCapture(event.pointerId); } catch { /* older browser */ }
    preview(event);
  });

  bar.addEventListener('pointermove', (event) => {
    if (dragging) preview(event);
  });

  const finish = async (event) => {
    if (!dragging) return;
    dragging = false;
    const total = activeKind === 'history' ? activeDuration : timelineTotal();
    if (!total) return;
    await seekTo(ratioAt(event) * total);
  };

  bar.addEventListener('pointerup', (event) => { void finish(event); });
  bar.addEventListener('pointercancel', () => { dragging = false; updateBar(); });
})();

$('playbackRate').addEventListener('change', applyPlaybackRate);
$('cfgRate').addEventListener('keydown', event => {
  if (event.key === 'Enter') saveConfig();
});
$('cfgSave').addEventListener('click', saveConfig);
$('cfgTest').addEventListener('click', testConfig);
$('cfgClearKey').addEventListener('click', clearKey);

// --- 本地模型设置 ---------------------------------------------------------
async function loadLocalSettings() {
  $('localSettings').hidden = activeProtocol !== 'openai';
  if (activeProtocol !== 'openai') return;
  try {
    const res = await fetch('/api/local-settings');
    const data = await res.json();
    if (!res.ok || data.available === false) {
      $('cfgStatus').textContent = data.error || '本地模型服务未连接';
      return;
    }

    // The field holds the path; the picker fills it in.
    $('localModel').value = data.settings?.modelDir || '';

    $('localClip').value = data.settings?.sampleDir || '';

    $('localBatch').value = String(data.settings?.batchSize ?? 16);
    $('localRefSec').value = String(data.settings?.referenceSeconds ?? 10);
  } catch (error) {
    $('cfgStatus').textContent = String(error.message || error);
  }
}

async function saveLocalSettings() {
  const body = {
    batchSize: Number($('localBatch').value || 16),
    referenceSeconds: Number($('localRefSec').value || 10),
  };
  const modelDir = $('localModel').value.trim();
  if (modelDir) body.modelDir = modelDir;

  // Both fields are directories now, so nothing has to be trimmed.
  const clipDir = $('localClip').value.trim();
  if (clipDir) body.sampleDir = clipDir;

  $('cfgStatus').textContent = '本地设置保存中…';
  const res = await fetch('/api/local-settings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  $('cfgStatus').textContent = data.message || data.error || (res.ok ? '已保存' : '保存失败');
}

async function reloadLocalModel() {
  $('cfgStatus').textContent = '正在重新加载模型…';
  const res = await fetch('/api/local-reload', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
  });
  const data = await res.json();
  $('cfgStatus').textContent = data.message || data.error || (res.ok ? '已重新加载' : '失败');
}

$('localSave').addEventListener('click', () => { void saveLocalSettings(); });

// The page's own settings are saved as they change.
elVoice.addEventListener('change', savePrefs);
elIns.addEventListener('input', savePrefs);
elLimit.addEventListener('change', savePrefs);
$('playbackRate').addEventListener('change', savePrefs);
$('localReload').addEventListener('click', () => { void reloadLocalModel(); });

// --- 记住上次的设置 -------------------------------------------------------
let savedPrefs = {};
let prefsTimer = null;

async function loadPrefs() {
  try {
    const res = await fetch('/api/prefs');
    const data = await res.json();
    savedPrefs = data.prefs || {};
  } catch {
    savedPrefs = {};
  }

  if (Array.isArray(savedPrefs.instructions) && savedPrefs.instructions.length) {
    instructionPresets = savedPrefs.instructions
      .filter(item => item && typeof item.name === 'string')
      .map(item => ({ name: item.name, text: String(item.text ?? '') }));
  }
  renderInstructionPresets();

  if (typeof savedPrefs.instruction === 'string') {
    elIns.value = savedPrefs.instruction;
  }
  if (savedPrefs.limit) {
    elLimit.value = String(savedPrefs.limit);
  }
  if (savedPrefs.wholeMode) {
    $('wholeMode').checked = true;
    document.body.classList.add('whole-mode');
  }
  if (savedPrefs.playbackRate) {
    $('playbackRate').value = String(savedPrefs.playbackRate);
  }
  // The voice is applied by loadVoices, once its options exist.
}

function collectPrefs() {
  const voice = currentVoiceSafely();
  return {
    voiceId: voice?.id || '',
    voiceModel: voice?.model || '',
    instruction: elIns.value,
    limit: currentLimit(),
    playbackRate: playbackSpeed(),
    wholeMode: wholeMode(),
  };
}

function savePrefs() {
  clearTimeout(prefsTimer);
  prefsTimer = setTimeout(() => {
    void fetch('/api/prefs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(collectPrefs()),
    }).catch(() => {});
  }, 600);
}

/** The selected voice, tolerating an empty list. */
function currentVoiceSafely() {
  try {
    return currentVoice();
  } catch {
    return null;
  }
}

/** Put the saved voice back after the options are rendered. */
function applySavedVoice() {
  const id = savedPrefs.voiceId;
  if (!id) return;
  const match = [...elVoice.options].find(option => {
    try { return JSON.parse(option.value).id === id; } catch { return false; }
  });
  if (match) elVoice.value = match.value;
}

/** Ask the server to open the native folder dialog for one field. */
async function chooseFolder(inputId) {
  const input = $(inputId);
  const status = $('cfgStatus');
  status.textContent = '正在打开文件夹选择框…';
  try {
    const res = await fetch('/api/pick-folder', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ initial: input.value.trim() }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (data.cancelled) { status.textContent = '已取消'; return; }
    input.value = data.path;
    status.textContent = '已选择，点「保存设置」生效';
  } catch (error) {
    status.textContent = String(error.message || error);
  }
}

document.querySelectorAll('[data-pick]').forEach(button => {
  button.addEventListener('click', () => { void chooseFolder(button.dataset.pick); });
});

// --- 自定义音色 -----------------------------------------------------------
function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('读取文件失败'));
    reader.readAsDataURL(file);
  });
}

function renderVoiceList(voices) {
  const list = $('voiceList');
  list.innerHTML = '';
  if (!voices?.length) {
    list.innerHTML = '<div class="hint">还没有自定义音色</div>';
    return;
  }
  for (const voice of voices) {
    const row = document.createElement('div');
    row.className = 'voice-row';

    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = voice.name;

    const meta = document.createElement('span');
    meta.className = 'meta';
    const marks = [];
    if (voice.transcript) marks.push('带文本');
    if (voice.cloudVoiceId) marks.push('云端');
    marks.push('本地');
    meta.textContent = `${voice.seconds}s · ${marks.join(' / ')}`;

    const remove = document.createElement('button');
    remove.textContent = '删除';
    remove.addEventListener('click', async () => {
      remove.disabled = true;
      remove.textContent = '删除中…';
      try {
        const res = await fetch('/api/custom-voices/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: voice.name }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

        // Both sides are reported, because either can fail on its own.
        const parts = [`已删除「${voice.name}」`];
        parts.push(data.local ? `本地：${data.local}` : '本地：已清除');
        parts.push(data.cloud ? `云端：${data.cloud}` : '云端：已清除');
        $('voiceStatus').textContent = parts.join('；');
      } catch (error) {
        $('voiceStatus').textContent = String(error.message || error);
      } finally {
        await loadCustomVoices();
  await refreshModelState();
        await loadVoices();
      }
    });

    row.append(name, meta, remove);
    list.appendChild(row);
  }
}

async function loadCustomVoices() {
  try {
    const res = await fetch('/api/custom-voices');
    const data = await res.json();
    if (!res.ok) {
      $('voiceStatus').textContent = data.error || '无法读取自定义音色';
      renderVoiceList([]);
      return;
    }
    renderVoiceList(data.voices || []);
  } catch (error) {
    $('voiceStatus').textContent = String(error.message || error);
  }
}

async function createVoice() {
  const name = $('voiceName').value.trim();
  const file = $('voiceFile').files[0];
  if (!name) { $('voiceStatus').textContent = '请填音色名字'; return; }
  if (!file) { $('voiceStatus').textContent = '请选择参考音频'; return; }

  $('voiceStatus').textContent = '正在上传，并同时登记到本地与云端…';
  try {
    const audioBase64 = await readFileAsBase64(file);
    const res = await fetch('/api/custom-voices', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name,
        transcript: $('voiceText').value.trim(),
        audioBase64,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    // Each provider can fail on its own, so both outcomes are reported.
    const parts = [`已创建「${name}」`];
    parts.push(data.local ? `本地：失败（${data.local}）` : '本地：可用');
    parts.push(data.cloud ? `云端：${data.cloud}` : '云端：已登记');
    $('voiceStatus').textContent = parts.join('；');

    $('voiceName').value = '';
    $('voiceText').value = '';
    $('voiceFile').value = '';
    await loadCustomVoices();
    // The dropdown has to pick up the new voice.
    await loadVoices();
  } catch (error) {
    $('voiceStatus').textContent = String(error.message || error);
  }
}

$('voiceCreate').addEventListener('click', () => { void createVoice(); });
$('voiceRefresh').addEventListener('click', () => { void loadCustomVoices(); });

void (async () => {
  // Each step is isolated AND time-boxed. A request to a service that is still
  // loading accepts the connection but never replies, and an unbounded await
  // there would stall every later step, leaving the page looking dead.
  const step = async (label, fn, ms = 4000) => {
    try {
      await Promise.race([
        Promise.resolve().then(fn),
        new Promise((_, reject) => setTimeout(() => reject(new Error('超时')), ms)),
      ]);
    } catch (error) {
      console.warn(`[init] ${label}:`, error?.message || error);
    }
  };

  // Model state first: it is cheap, it does not touch the slow service, and it
  // is the line the user looks at when something seems stuck.
  await step('modelState', refreshModelState, 3000);
  await step('config', loadConfig, 3000);
  await step('prefs', loadPrefs, 3000);
  await step('voices', loadVoices, 5000);
  if (activeProtocol === 'openai') await step('localSettings', loadLocalSettings, 5000);
  await step('customVoices', loadCustomVoices, 5000);
  await step('history', refreshHistory, 5000);
})();
</script>
</body>
</html>
"""


def open_window(url: str) -> str:
    """Open the reader as its own window, falling back to a normal tab.

    A Chromium app window has no address bar and its own taskbar entry, so the
    reader looks like an application rather than a page in the user's browser.
    """
    candidates = [
        pathlib.Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "Microsoft/Edge/Application/msedge.exe",
        pathlib.Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        / "Microsoft/Edge/Application/msedge.exe",
        pathlib.Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        / "Google/Chrome/Application/chrome.exe",
        pathlib.Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "Google/Chrome/Application/chrome.exe",
        pathlib.Path(os.environ.get("LOCALAPPDATA", ""))
        / "Google/Chrome/Application/chrome.exe",
    ]

    # A separate profile is what makes the window standalone: handed to the
    # running browser, --app is taken over and becomes an ordinary tab with the
    # profile name in the title, which is not what a dedicated reader should be.
    profile = HERE / "browser-profile"
    profile.mkdir(parents=True, exist_ok=True)

    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    for exe in candidates:
        if not exe.exists():
            continue
        try:
            subprocess.Popen(
                [
                    str(exe),
                    f"--app={url}",
                    f"--user-data-dir={profile}",
                    "--window-size=1180,860",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
                creationflags=flags,
                close_fds=True,
            )
            return exe.name
        except OSError:
            continue

    # No Chromium browser available: a plain tab is still better than nothing.
    webbrowser.open_new(url)
    return "default browser"


def main() -> int:
    parser = argparse.ArgumentParser(description="独立朗读器")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if not api_key():
        print("警告：未找到 API Key。设置 DASHSCOPE_API_KEY 后重新启动。")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"朗读器已启动：{url}")
    print("按 Ctrl+C 退出")

    if not args.no_browser:
        def launch() -> None:
            opened = open_window(url)
            print(f"已用 {opened} 打开独立窗口")

        threading.Timer(0.6, launch).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
