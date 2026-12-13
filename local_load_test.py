"""Load the local Qwen3-TTS-0.6B-Base checkpoint and synthesize one line.

This is the reference for wiring a local model into the reader: load once, then
`generate_voice_clone` per line with a reference clip.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

MODEL_DIR = Path(r"C:\models\Qwen3-TTS-12Hz-0.6B-Base")
SAMPLE_DIR = Path(
    r"%APPDATA%\localapp"
    r"\data\voice-library\samples"
)
OUT = Path(r"E:\linux\project\tts-reader\local-test.wav")
TARGET_SR = 24000


def reference_clip() -> tuple[np.ndarray, int]:
    """Use the clip the cloned voice was enrolled from, resampled to 24 kHz.

    SoX is not installed, so librosa does the resampling instead of letting the
    package shell out to a binary that is not there.
    """
    clips = sorted(SAMPLE_DIR.glob("*"))
    if not clips:
        raise SystemExit(f"no reference clip under {SAMPLE_DIR}")
    path = clips[0]
    audio, rate = sf.read(str(path), always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != TARGET_SR:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=rate, target_sr=TARGET_SR)
    # Cloning only needs a short sample; a long clip costs memory in the
    # speaker encoder without improving the result.
    audio = audio[: TARGET_SR * 10]
    print(f"reference: {path.name[:24]}…  {len(audio) / TARGET_SR:.1f}s @ {TARGET_SR} Hz")
    return audio.astype(np.float32), TARGET_SR


def main() -> int:
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"vram free {free / 2**30:.2f} GB of {total / 2**30:.2f} GB "
              f"({torch.cuda.get_device_name(0)})")

    started = time.time()
    # bfloat16 on both devices: the checkpoint is bf16, float32 would need
    # 3.7 GB for the talker alone plus 1.3 GB for the tokenizer, which does not
    # fit in 6 GB of VRAM either. Ampere has native bf16, so the GPU keeps the
    # speed without the memory cost.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Qwen3TTSModel.from_pretrained(
        str(MODEL_DIR),
        device_map=device,
        dtype=torch.bfloat16,
        # The package defaults to eager attention; the fused SDPA kernel that
        # ships with torch is what makes the GPU path usable.
        attn_implementation="sdpa",
    )
    print(f"device: {device}")
    print(f"loaded in {time.time() - started:.1f}s")

    ref_audio, ref_sr = reference_clip()

    text = "你好，这是本地模型合成的一段测试语音。"
    started = time.time()
    wavs, sr = model.generate_voice_clone(
        text=text,
        language="Chinese",
        ref_audio=(ref_audio, ref_sr),
        ref_text=None,
        # Without a transcript the model can only use the speaker embedding;
        # ICL mode would require the exact words of the reference clip.
        x_vector_only_mode=True,
    )
    elapsed = time.time() - started

    audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    sf.write(str(OUT), np.asarray(audio), sr)
    duration = len(np.asarray(audio)) / sr
    print(f"generated {duration:.2f}s audio in {elapsed:.1f}s "
          f"({duration / elapsed:.2f}× realtime)")
    print(f"saved {OUT}  {OUT.stat().st_size / 1024:.0f} KB  sr={sr}")
    return 0


if __name__ == "__main__":
    sys.exit(main())