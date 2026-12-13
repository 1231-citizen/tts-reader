"""Serve the local Qwen3-TTS model over the OpenAI speech API.

The reader talks to this the same way it talks to any OpenAI-compatible server,
so switching the reader to "local model" needs nothing but this endpoint.

Batching matters: one line at a time is far slower than real time on this
hardware, while a batch of sixteen runs at about two and a half times real time.
The batch is therefore filled from a queue and served in one forward pass.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
import queue
import sys
import threading
import time
import urllib.request
import wave
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS_FILE = HERE / "local-tts-settings.json"

DEFAULT_SETTINGS = {
    # The checkpoint to load.
    "modelDir": r"C:\models\Qwen3-TTS-12Hz-0.6B-Base",
    # Where the reference clips live; the first one is used for cloning.
    "sampleDir": (
        str(HERE / "voices" / "samples")
    ),
    # How many lines are generated in one pass. Kept modest: a large batch
    # drives the GPU to its ceiling and the fans to full speed.
    "batchSize": 6,
    # Idle time between batches so the fans can slow down again.
    "batchPause": 1.0,
    # How much of the reference clip is used; cloning needs a short sample.
    "referenceSeconds": 10.0,
}

_model = None
_prompt = None
_prompt_dir = None
_lock = threading.Lock()
_settings_lock = threading.Lock()
_librosa = None


def quiet_librosa():
    """Import librosa without its harmless but noisy SoX probe output."""
    global _librosa
    if _librosa is None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            import librosa as module
        _librosa = module
    return _librosa


def load_settings() -> dict:
    """The current settings, with the defaults filling in anything missing."""
    settings = dict(DEFAULT_SETTINGS)
    try:
        stored = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        if isinstance(stored, dict):
            settings.update({k: v for k, v in stored.items() if v is not None})
    except Exception:  # noqa: BLE001 - a missing file is the first run
        pass
    return settings


def save_settings(settings: dict) -> None:
    SETTINGS_FILE.write_text(
        json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def model_dir() -> Path:
    return Path(load_settings()["modelDir"])


def sample_dir() -> Path:
    return Path(load_settings()["sampleDir"])


def batch_pause() -> float:
    """Seconds to idle between batches, so the fans can settle."""
    try:
        return max(0.0, min(10.0, float(load_settings().get("batchPause", 1.0))))
    except (TypeError, ValueError):
        return 1.0


def batch_size() -> int:
    try:
        value = int(load_settings()["batchSize"])
    except (TypeError, ValueError):
        return DEFAULT_SETTINGS["batchSize"]
    return max(1, min(64, value))


def reference_seconds() -> float:
    try:
        value = float(load_settings()["referenceSeconds"])
    except (TypeError, ValueError):
        return DEFAULT_SETTINGS["referenceSeconds"]
    return max(2.0, min(60.0, value))


TARGET_SR = 24000

# The model takes full language names; the reader speaks in short codes.
LANGUAGE_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
    "auto": "Auto",
}


def language_name(code: str) -> str:
    """The model-facing name for a language code, tolerant of either form."""
    value = str(code or "zh").strip()
    if value.lower() in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[value.lower()]
    # A caller may already have passed "Chinese".
    for name in LANGUAGE_NAMES.values():
        if name.lower() == value.lower():
            return name
    return "Chinese"


def best_window(audio, rate: int, seconds: float,
                 frame_ms: int = 20, step_ms: int = 500,
                 search_limit: float = 150.0):
    # The search stays in the opening minutes: later parts of a long recording
    # are often where the content enrollment refuses lives.
    """Return (offset_samples, info) for the window most worth cloning.

    Windows are scored on the share of frames that carry speech, because silence
    teaches the model nothing, and on how steady the level is, because a window
    that runs from a whisper into a shout clones inconsistently. Windows opening
    right after a pause are preferred, since enrollment needs a phrase boundary.
    """
    import numpy as np

    frame = max(1, int(rate * frame_ms / 1000))
    frames_total = len(audio) // frame
    wanted = int(seconds * rate)
    if frames_total < 20 or len(audio) <= wanted * 1.1:
        return 0, {"reason": "clip too short to choose from"}

    trimmed = audio[: frames_total * frame].reshape(frames_total, frame)
    energy = np.sqrt(np.mean(trimmed.astype("float64") ** 2, axis=1))

    loud = float(np.percentile(energy, 90))
    if loud <= 0:
        return 0, {"reason": "silent"}
    speech = (energy > loud * 0.05).astype("float64")

    # Cumulative sums turn each candidate into an O(1) lookup.
    span = max(1, int(seconds * 1000 / frame_ms))
    step = max(1, int(step_ms / frame_ms))
    limit_frames = min(frames_total, int(search_limit * 1000 / frame_ms))
    starts = list(range(0, max(1, limit_frames - span), step))
    if not starts:
        return 0, {"reason": "no room for a window"}

    cs_speech = np.cumsum(np.insert(speech, 0, 0.0))
    cs_energy = np.cumsum(np.insert(energy, 0, 0.0))
    cs_energy2 = np.cumsum(np.insert(energy ** 2, 0, 0.0))

    quiet = energy < loud * 0.05
    need_quiet = max(1, int(150 / frame_ms))
    starts_quiet_before = np.zeros(len(quiet), dtype=bool)
    run = 0
    for index, is_quiet in enumerate(quiet):
        starts_quiet_before[index] = run >= need_quiet
        run = run + 1 if is_quiet else 0

    best = None
    for start in starts:
        end = start + span
        speech_ratio = (cs_speech[end] - cs_speech[start]) / span
        mean_e = (cs_energy[end] - cs_energy[start]) / span
        if mean_e <= 0:
            continue
        var = max(0.0, (cs_energy2[end] - cs_energy2[start]) / span - mean_e ** 2)
        stability = 1.0 - min(1.0, (var ** 0.5) / mean_e)
        score = speech_ratio * 0.7 + stability * 0.3
        # A window that opens mid-phrase is penalised; enrollment rejects those.
        if not starts_quiet_before[start]:
            score -= 0.25
        if best is None or score > best[0]:
            best = (score, start)

    if best is None:
        return 0, {"reason": "no candidate scored"}

    score, start = best
    offset = start * frame
    info = {
        "score": round(float(score), 3),
        "startSeconds": round(offset / rate, 2),
        "windowSeconds": round(seconds, 1),
        "speechRatio": round(
            float((cs_speech[start + span] - cs_speech[start]) / span), 3),
    }
    return offset, info


def speech_onset(audio, rate: int, frame_ms: int = 20, quiet_ms: int = 150):
    """Find a sample index where a phrase starts after a short pause.

    Returns 0 when no clear boundary exists in the first few seconds, because
    the very beginning of a file is usually a valid onset already.
    """
    import numpy as np

    frame = max(1, int(rate * frame_ms / 1000))
    frames = len(audio) // frame
    if frames < 10:
        return 0

    trimmed = audio[: frames * frame].reshape(frames, frame)
    energy = np.sqrt(np.mean(trimmed.astype("float64") ** 2, axis=1))
    loud = float(np.percentile(energy, 90))
    if loud <= 0:
        return 0

    # A frame counts as quiet when it sits far below the loud level.
    quiet = energy < loud * 0.05
    need = max(1, int(quiet_ms / frame_ms))

    run = 0
    for index, is_quiet in enumerate(quiet):
        if is_quiet:
            run += 1
            continue
        # The pause just ended here; this frame is the start of speech.
        if run >= need:
            return index * frame
        run = 0
    return 0


def read_clip_head(source, seconds: float):
    """Read at most `seconds` of a clip, mono, as float32.

    `source` is a path or a file-like object. A short lead-in is read first so
    the clip can start on a phrase boundary; reading the whole file would
    allocate tens of megabytes that cloning never uses.
    """
    import soundfile as sf

    # SoundFile accepts a path and a BytesIO alike, and reports the rate before
    # any frames are read, so the frame count can be computed up front.
    with sf.SoundFile(source) as handle:
        rate = handle.samplerate
        wanted = max(1, int(rate * max(1.0, seconds)))
        # Read a few extra seconds to look for a boundary inside them.
        lead = min(int(rate * 8), max(0, handle.frames - wanted))
        handle.seek(0)
        audio = handle.read(frames=wanted + lead, dtype="float32", always_2d=False)

    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1, dtype="float32")

    if len(audio) > wanted:
        # Long recordings get the best window; a short one starts where it is.
        offset, _info = best_window(audio, rate, seconds)
        if offset:
            audio = audio[offset: offset + wanted]
        else:
            start = speech_onset(audio, rate)
            audio = audio[start: start + wanted]
    return audio, rate


def prepare_voice_audio(source: str) -> dict:
    """Create mono WAV and compressed enrollment clips for the reader.

    This helper keeps app.py free of third-party imports while preserving the
    existing voice-creation behaviour. It only reads the first 30 seconds.
    """
    import soundfile as sf

    with sf.SoundFile(source) as probe:
        total_seconds = probe.frames / max(1, probe.samplerate)

    audio, rate = read_clip_head(source, 30.0)
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak < 1e-4:
        raise ValueError("音频是静音，请换一段有人声的")

    wav_buffer = io.BytesIO()
    sf.write(wav_buffer, audio, rate, format="WAV", subtype="PCM_16")
    cloud_buffer = io.BytesIO()
    try:
        sf.write(cloud_buffer, audio, rate, format="MP3",
                 subtype="MPEG_LAYER_III")
    except Exception:  # noqa: BLE001 - older libsndfile builds lack MP3
        cloud_buffer = io.BytesIO(wav_buffer.getvalue())

    return {
        "ok": True,
        "wavBase64": base64.b64encode(wav_buffer.getvalue()).decode("ascii"),
        "cloudBase64": base64.b64encode(cloud_buffer.getvalue()).decode("ascii"),
        "totalSeconds": round(total_seconds, 3),
        "keptSeconds": round(len(audio) / max(1, rate), 3),
    }


VOICES_DIR = HERE / 'voices'
VOICES_INDEX = VOICES_DIR / 'index.json'
_voice_prompts: dict[str, object] = {}
_voice_lock = threading.Lock()


def load_voices() -> dict:
    # The custom voices, keyed by name.
    try:
        data = json.loads(VOICES_INDEX.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - a missing index is an empty library
        return {}


def save_voices(voices: dict) -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_INDEX.write_text(
        json.dumps(voices, ensure_ascii=False, indent=1), encoding='utf-8'
    )


def slug(name: str) -> str:
    # A file name that cannot escape the voices directory.
    safe = ''.join(c for c in name if c.isalnum() or c in '-_')[:40]
    return safe or 'voice'


def voice_prompt(name: str):
    # Build, cache, and return the clone prompt for a custom voice.
    entry = load_voices().get(name)
    if not entry:
        return None

    audio_path = VOICES_DIR / entry['file']
    if not audio_path.exists():
        return None

    key = f'{name}:{audio_path.stat().st_mtime_ns}'
    with _voice_lock:
        cached = _voice_prompts.get(key)
        if cached is not None:
            return cached

    librosa = quiet_librosa()

    audio, rate = read_clip_head(str(audio_path), reference_seconds())
    if rate != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=TARGET_SR)

    transcript = str(entry.get('transcript', '')).strip()
    prompt = _model.create_voice_clone_prompt(
        ref_audio=(audio.astype('float32'), TARGET_SR),
        ref_text=transcript or None,
        # With a transcript the model copies the delivery, not just the timbre.
        x_vector_only_mode=not transcript,
    )

    with _voice_lock:
        _voice_prompts[key] = prompt
    return prompt


def load_model():
    """Load the checkpoint and build the clone prompt once."""
    global _model, _prompt

    librosa = quiet_librosa()
    import torch
    from qwen_tts import Qwen3TTSModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    directory = model_dir()
    print(f"loading {directory} on {device}", flush=True)

    started = time.time()
    model = Qwen3TTSModel.from_pretrained(
        str(directory),
        device_map=device,
        dtype=torch.bfloat16,
        # The package defaults to eager attention; the fused SDPA kernel that
        # ships with torch is what makes the GPU path usable.
        attn_implementation="sdpa",
    )
    print(f"model ready in {time.time() - started:.1f}s", flush=True)

    clips = sorted(sample_dir().glob("*"))
    if not clips:
        raise SystemExit(f"no reference clip under {sample_dir()}")
    audio, rate = read_clip_head(str(clips[0]), reference_seconds())
    if rate != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=TARGET_SR)
    # Cloning only needs a short sample; a long clip costs memory without
    # improving the result.
    audio = audio[: int(TARGET_SR * reference_seconds())]

    _prompt = model.create_voice_clone_prompt(
        ref_audio=(audio.astype(np.float32), TARGET_SR),
        ref_text=None,
        x_vector_only_mode=True,
    )
    print(f"clone prompt ready ({clips[0].name[:20]}…)", flush=True)
    _model = model
    return model


def synthesize_batch(items: list[dict]) -> list[bytes]:
    """Synthesize several lines in one forward pass and return WAV bytes."""
    import torch

    # The OpenAI protocol names the line "input".
    texts = [str(item.get("input", "")).strip() for item in items]
    speed = float(items[0].get("speed", 1.0) or 1.0)

    with _lock:
        started = time.time()
        # A named custom voice wins; otherwise the default clip is used.
        requested = str(items[0].get('voice', '') or '').strip()
        prompt = None
        if requested and requested not in ('local', 'default'):
            prompt = voice_prompt(requested)
        if prompt is None:
            prompt = _prompt
            use_x_vector = True
        else:
            entry = load_voices().get(requested, {})
            use_x_vector = not str(entry.get('transcript', '')).strip()

        with torch.inference_mode():
            # A ceiling on generated frames keeps a bad prompt from looping:
            # the longest line sets the budget, with generous headroom.
            longest = max(len(t) for t in texts) if texts else 0
            budget = max(4096, int(longest * 120))
            wavs, sr = _model.generate_voice_clone(
                text=texts,
                # Each line carries the language it should be spoken in.
                language=[language_name(str(item.get("language", "zh")))
                          for item in items],
                voice_clone_prompt=prompt,
                x_vector_only_mode=use_x_vector,
                max_new_tokens=budget,
            )
        elapsed = time.time() - started

    total = sum(len(np.asarray(w)) / sr for w in wavs)
    print(f"batch {len(items)}: {elapsed:.1f}s -> {total:.2f}s audio "
          f"({total / elapsed:.2f}x realtime)", flush=True)

    out = []
    for wave_data in wavs:
        audio = np.asarray(wave_data, dtype=np.float32)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sr)
            handle.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes())
        out.append(buffer.getvalue())
    return out


class Worker(threading.Thread):
    """Collect requests and serve them in batches."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.queue: queue.Queue = queue.Queue()

    def run(self) -> None:
        while True:
            first = self.queue.get()
            batch = [first]
            # Take whatever else is waiting, so a burst becomes one pass.
            limit = batch_size()
            while len(batch) < limit:
                try:
                    batch.append(self.queue.get_nowait())
                except queue.Empty:
                    break
            try:
                wavs = synthesize_batch([item["request"] for item in batch])
            except Exception as error:  # noqa: BLE001 - report to the caller
                for item in batch:
                    item["error"] = str(error)
                    item["done"].set()
                continue
            for item, blob in zip(batch, wavs):
                item["audio"] = blob
                item["done"].set()

            if batch_pause() > 0 and len(batch) > 1:
                time.sleep(batch_pause())

    def submit(self, request: dict) -> tuple[bytes | None, str | None]:
        item: dict = {"request": request, "done": threading.Event()}
        self.queue.put(item)
        item["done"].wait()
        return item.get("audio"), item.get("error")


class BatchWorker:
    """Generate a whole document in one pass.

    The model produces a line roughly five times slower than real time on its
    own, so a document has to be generated as one batch and played afterwards.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()

    def generate(self, texts: list[str], voice: str = "",
                 language: str = "zh") -> list[bytes]:
        if not texts:
            return []
        with self.lock:
            # Voice and language have to survive: without them the batch clones
            # the default sample and speaks Chinese, and a Japanese script on a
            # mismatched prompt can make the model generate without stopping.
            requests = [
                {"input": text, "speed": 1.0, "voice": voice, "language": language}
                for text in texts
            ]
            return synthesize_batch(requests)


BATCH_WORKER = BatchWorker()


WORKER = Worker()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        return

    def handle(self):
        # A stopped browser request is expected; do not print a socket traceback.
        try:
            super().handle()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/v1/audio/voices"):
            names = ["local"] + [v["name"] for v in list_custom_voices()]
            body = json.dumps({"voices": names}).encode()
            self._send(body, "application/json")
        elif self.path.startswith("/health"):
            body = json.dumps({
                "ok": True,
                "model": str(model_dir()),
                "settings": load_settings(),
            }).encode()
            self._send(body, "application/json")
        elif self.path.startswith("/admin/settings"):
            body = json.dumps({
                "settings": load_settings(),
                "models": known_models(),
                "clips": reference_clips(),
                "voices": list_custom_voices(),
            }).encode()
            self._send(body, "application/json")
        elif self.path.startswith("/admin/voices"):
            body = json.dumps({"voices": list_custom_voices()}).encode()
            self._send(body, "application/json")
        else:
            self._send(b"{}", "application/json", 404)

    def do_POST(self):  # noqa: N802
        if self.path.startswith("/admin/voices/delete"):
            self.delete_voice()
            return
        if self.path.startswith("/admin/voices"):
            self.create_voice()
            return
        if self.path.startswith("/admin/settings"):
            self.save_settings()
            return
        if self.path.startswith("/admin/reload"):
            length = int(self.headers.get("Content-Length", "0"))
            try:
                if length:
                    self.rfile.read(length)
            except Exception:  # noqa: BLE001 - the body is optional
                pass
            ok, message = reload_model()
            self._send(json.dumps({"ok": ok, "message": message}).encode(),
                       "application/json", 200 if ok else 500)
            return
        if self.path.startswith("/v1/audio/batch"):
            self.handle_batch()
            return
        if not self.path.startswith("/v1/audio/speech"):
            self._send(b"{}", "application/json", 404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(b'{"error":"bad json"}', "application/json", 400)
            return

        text = str(payload.get("input", "")).strip()
        if not text:
            self._send(b'{"error":"empty input"}', "application/json", 400)
            return

        audio, error = WORKER.submit(payload)
        if error:
            self._send(json.dumps({"error": error}).encode(), "application/json", 500)
            return
        self._send(audio or b"", "audio/wav")


    def create_voice(self) -> None:
        # Store a reference clip and its transcript as a named voice.
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(b'{"error":"bad json"}', "application/json", 400)
            return

        name = str(payload.get("name", "")).strip()
        if not name:
            self._send(b'{"error":"\u8bf7\u586b\u97f3\u8272\u540d\u5b57"}', "application/json", 400)
            return

        encoded = str(payload.get("audioBase64", "")).strip()
        if encoded.startswith("data:") and "," in encoded:
            encoded = encoded.split(",", 1)[1]
        if not encoded:
            self._send(b'{"error":"\u8bf7\u4e0a\u4f20\u53c2\u8003\u97f3\u9891"}', "application/json", 400)
            return

        try:
            raw = base64.b64decode(encoded)
        except Exception as error:  # noqa: BLE001 - the message is the result
            detail = f"{type(error).__name__}: {error} (len={len(encoded)})"
            print("decode failed:", detail, flush=True)
            body = json.dumps({"error": f"\u97f3\u9891\u6570\u636e\u65e0\u6cd5\u89e3\u7801\uff1a{detail}"},
                              ensure_ascii=False).encode()
            self._send(body, "application/json", 400)
            return

        try:
            import io as _io
            librosa = quiet_librosa()
            import numpy as np
            import soundfile as sf

            audio, rate = read_clip_head(_io.BytesIO(raw), reference_seconds())
            if rate != TARGET_SR:
                audio = librosa.resample(audio, orig_sr=rate, target_sr=TARGET_SR)
            audio = audio[: int(TARGET_SR * reference_seconds())]

            peak = float(np.abs(audio).max()) if len(audio) else 0.0
            if peak < 1e-4:
                raise ValueError("\u97f3\u9891\u662f\u9759\u97f3\uff0c\u8bf7\u6362\u6709\u4eba\u58f0\u7684")

            VOICES_DIR.mkdir(parents=True, exist_ok=True)
            file_name = f"{slug(name)}.wav"
            sf.write(str(VOICES_DIR / file_name), audio, TARGET_SR)
        except Exception as error:  # noqa: BLE001 - the message is the result
            message = str(error)
            body = json.dumps({"error": f"\u97f3\u9891\u5904\u7406\u5931\u8d25\uff1a{message}"},
                              ensure_ascii=False).encode()
            self._send(body, "application/json", 400)
            return

        voices = load_voices()
        voices[name] = {
            "file": file_name,
            "transcript": str(payload.get("transcript", "")).strip(),
            "seconds": round(len(audio) / TARGET_SR, 2),
        }
        save_voices(voices)
        body = json.dumps({"ok": True, "voices": list_custom_voices()},
                          ensure_ascii=False).encode()
        self._send(body, "application/json")

    def delete_voice(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            payload = {}

        name = str(payload.get("name", "")).strip()
        voices = load_voices()
        entry = voices.pop(name, None)
        if entry:
            try:
                (VOICES_DIR / entry["file"]).unlink(missing_ok=True)
            except Exception:  # noqa: BLE001 - a stale file is harmless
                pass
            save_voices(voices)
        body = json.dumps({"ok": True, "voices": list_custom_voices()},
                          ensure_ascii=False).encode()
        self._send(body, "application/json")

    def save_settings(self) -> None:
        """Store the settings the reader edited and reload when needed."""
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(b'{"error":"bad json"}', "application/json", 400)
            return

        settings = load_settings()
        previous_model = settings["modelDir"]

        for key in ("modelDir", "sampleDir"):
            if key in payload:
                value = str(payload[key] or "").strip()
                if value:
                    settings[key] = value
        if "batchSize" in payload:
            try:
                settings["batchSize"] = max(1, min(64, int(payload["batchSize"])))
            except (TypeError, ValueError):
                self._send(b'{"error":"batchSize must be a number"}', "application/json", 400)
                return
        if "referenceSeconds" in payload:
            try:
                settings["referenceSeconds"] = max(2.0, min(60.0, float(payload["referenceSeconds"])))
            except (TypeError, ValueError):
                self._send(b'{"error":"referenceSeconds must be a number"}', "application/json", 400)
                return

        save_settings(settings)
        message = "设置已保存"
        if settings["modelDir"] != previous_model:
            ok, detail = reload_model()
            message = detail if ok else f"设置已保存，但重新加载失败：{detail}"
        self._send(json.dumps({"ok": True, "message": message,
                                "settings": settings}, ensure_ascii=False).encode(),
                   "application/json")

    def handle_batch(self) -> None:
        """Generate every segment of a document and answer with them all."""
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(b'{"error":"bad json"}', "application/json", 400)
            return

        raw = payload.get("input")
        if isinstance(raw, str):
            texts = [raw]
        elif isinstance(raw, list):
            texts = [str(item) for item in raw]
        else:
            self._send(b'{"error":"input must be a string or a list"}', "application/json", 400)
            return

        texts = [text for text in texts if text.strip()]
        if not texts:
            self._send(b'{"error":"nothing to generate"}', "application/json", 400)
            return

        voice = str(payload.get("voice", "") or "").strip()
        language = str(payload.get("language", "zh") or "zh").strip()

        started = time.time()
        try:
            wavs = BATCH_WORKER.generate(texts, voice, language)
        except Exception as error:  # noqa: BLE001 - report to the caller
            self._send(json.dumps({"error": str(error)}).encode(), "application/json", 500)
            return

        # The audio is returned as a zip so one response carries every segment.
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for index, blob in enumerate(wavs):
                archive.writestr(f"{index:04d}.wav", blob)
        print(f"batch route: {len(texts)} segments in {time.time() - started:.1f}s",
              flush=True)
        self._send(buffer.getvalue(), "application/zip")


def known_models() -> list[dict]:
    """The checkpoints that are present on disk."""
    roots = [Path(os.environ.get("MODEL_ROOTS", "models,downloads").split(",")[0]).parent / "models",
        *[Path(x) for x in os.environ.get("MODEL_ROOTS", "models,downloads").split(",")[1:]]]
    found = []
    for root in roots:
        if not root.exists():
            continue
        for candidate in sorted(root.glob("*")):
            if not candidate.is_dir():
                continue
            if (candidate / "config.json").exists() and (candidate / "model.safetensors").exists():
                found.append({
                    "path": str(candidate),
                    "name": candidate.name,
                    "sizeMB": sum(f.stat().st_size for f in candidate.rglob("*.safetensors")) // (1024 * 1024),
                })
    return found


def reference_clips() -> list[dict]:
    """The reference clips that can be used for cloning."""
    directory = sample_dir()
    if not directory.exists():
        return []
    clips = []
    for path in sorted(directory.glob("*")):
        if path.is_file():
            clips.append({"path": str(path), "name": path.name[:48], "sizeMB": path.stat().st_size // 1024})
    return clips


def reload_model() -> tuple[bool, str]:
    """Load the model again, so a changed model path takes effect."""
    global _model, _prompt
    with _lock:
        try:
            load_model()
        except Exception as error:  # noqa: BLE001 - the message is the result
            return False, str(error)
    return True, "模型已重新加载"


def list_custom_voices() -> list[dict]:
    # The custom voices, ready for the reader's dropdown.
    return [
        {"name": name, "transcript": str(entry.get("transcript", "")),
         "seconds": entry.get("seconds", 0)}
        for name, entry in sorted(load_voices().items())
    ]


def already_running(port: int, host: str) -> bool:
    """Whether a service is already answering on this port."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=3) as response:
            return response.status == 200
    except Exception:  # noqa: BLE001 - no answer means it is not running
        return False


def memory_hint() -> str:
    """What to do when the model does not fit in memory."""
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    megabyte = 1024 * 1024
    return (
        f"可用物理内存 {status.ullAvailPhys // megabyte} MB，"
        f"可用提交额度 {status.ullAvailPageFile // megabyte} MB。"
        "模型加 CUDA 上下文大约需要 8 GB 提交额度。"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Qwen3-TTS service")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--prepare-audio", metavar="PATH",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.prepare_audio:
        try:
            result = prepare_voice_audio(args.prepare_audio)
            print(json.dumps(result, ensure_ascii=False))
            return 0
        except Exception as error:  # noqa: BLE001 - the caller reports it
            print(f"音频处理失败：{error}", file=sys.stderr)
            return 1

    if already_running(args.port, args.host):
        print(f"本地模型服务已在 http://{args.host}:{args.port} 运行，直接复用。", flush=True)
        return 0

    try:
        load_model()
    except (OSError, MemoryError) as error:
        # 1455 is "the paging file is too small"; it means the commit limit
        # is exhausted, not that the install is broken.
        if "1455" in str(error) or "WinError 1455" in str(error):
            print("加载模型失败：提交额度不足（页面文件太小）。", flush=True)
            print(memory_hint(), flush=True)
            print("请关闭占用内存的程序后重试，或重启让新的页面文件配置生效。", flush=True)
        else:
            print(f"加载模型失败：{error}", flush=True)
        return 1
    WORKER.start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"local TTS on http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
