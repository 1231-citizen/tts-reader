"""A minimal OpenAI-compatible TTS server, used to prove the local path works.

It answers the two routes a local model needs and makes the audio length depend
on `speed`, so a test can tell whether the rate was passed through.
"""

import base64
import io
import json
import math
import struct
import threading
import wave
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RATE = 24000


def tone(seconds: float) -> bytes:
    frames = int(RATE * seconds)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        for index in range(frames):
            value = int(6000 * math.sin(2 * math.pi * 440 * index / RATE))
            handle.writeframes(struct.pack("<h", value))
    return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        return

    def do_GET(self):
        if self.path.startswith("/v1/audio/voices"):
            body = json.dumps({"voices": ["alloy", "nova"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_POST(self):
        if self.path.startswith("/api/v1/services/audio/tts/SpeechSynthesizer"):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            text = str(payload.get("input", {}).get("text", ""))
            rate = float(payload.get("parameters", {}).get("rate", 1) or 1)
            blob = tone(max(0.2, len(text) / 10 / rate))
            body = json.dumps({
                "output": {
                    "audio": {
                        "data": base64.b64encode(blob).decode("ascii"),
                    },
                },
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path.startswith("/v1/audio/batch"):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            texts = payload.get("input", [])
            if isinstance(texts, str):
                texts = [texts]
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for index, text in enumerate(texts):
                    archive.writestr(
                        f"{index:04d}.wav",
                        tone(max(0.2, len(str(text)) / 10)),
                    )
            body = buffer.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if not self.path.startswith("/v1/audio/speech"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")

        # Ten characters of input take one second at speed 1.
        speed = float(payload.get("speed", 1.0) or 1.0)
        seconds = max(0.2, len(str(payload.get("input", ""))) / 10 / speed)
        blob = tone(seconds)

        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8899), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("mock local TTS on http://127.0.0.1:8899", flush=True)
    threading.Event().wait()
