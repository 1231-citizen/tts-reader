"""Break the generation time into its stages."""
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

MODEL_DIR = r"C:\models\Qwen3-TTS-12Hz-0.6B-Base"
SAMPLES = Path(
    r"%APPDATA%\localapp"
    r"\data\voice-library\samples"
)

model = Qwen3TTSModel.from_pretrained(
    MODEL_DIR, device_map="cuda", dtype=torch.bfloat16,
    attn_implementation="sdpa",
)

clip = sorted(SAMPLES.glob("*"))[0]
audio, rate = sf.read(str(clip), always_2d=False)
if audio.ndim > 1:
    audio = audio.mean(axis=1)
import librosa
if rate != 24000:
    audio = librosa.resample(audio.astype(np.float32), orig_sr=rate, target_sr=24000)
audio = audio[: 24000 * 10]

t0 = time.time()
prompt = model.create_voice_clone_prompt(
    ref_audio=(audio.astype(np.float32), 24000), ref_text=None, x_vector_only_mode=True
)
print(f"prompt build: {time.time() - t0:.1f}s")

texts = ["你好，这是本地模型合成的一段测试语音。"] * 32
t0 = time.time()
wavs, sr = model.generate_voice_clone(
    text=texts, language=["Chinese"] * 32,
    voice_clone_prompt=prompt, x_vector_only_mode=True,
)
batch = time.time() - t0
total = sum(len(np.asarray(w)) / sr for w in wavs)
print(f"batch of 32: {batch:.1f}s -> {total:.2f}s audio ({total/batch:.2f}x realtime)")