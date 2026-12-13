"""Turn a Bilibili video into a clone-ready voice.

A voice needs two things: a clean clip of one speaker, and the exact text that
clip contains. Bilibili supplies both when the video carries subtitles: the
audio track, and a subtitle file whose cue timings say precisely which words
are spoken when. This tool downloads the track, cuts it on those cue
boundaries, joins neighbouring cues until the clip is long enough to clone
from, and hands the pair to the reader.

Usage:
    python bili_voice.py --url BV1xx411c7mD --name 某人
    python bili_voice.py --url <url> --dry-run          # 只看能切出什么
    python bili_voice.py --url <url> --cookies cookies.txt --create
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
OUT_ROOT = HERE / "bili-samples"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")

# Cloning wants a few seconds of speech: shorter has too little timbre, longer
# dilutes it with whatever else the clip contains.
MIN_CLIP = 8.0
MAX_CLIP = 30.0
TARGET_CLIP = 20.0

# A cue shorter than this is usually a sound effect or a stray word.
MIN_CUE = 0.6


def ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg_dir() -> str:
    """A directory holding a binary that is actually named ffmpeg.

    yt-dlp looks for a file named `ffmpeg` in the directory it is given, but the
    binary that ships with imageio-ffmpeg is called ffmpeg-win-x86_64-vX.exe, so
    a copy under the expected name is made once and reused.
    """
    source = pathlib.Path(ffmpeg())
    target_dir = HERE / "bin"
    target = target_dir / ("ffmpeg.exe" if source.suffix == ".exe" else "ffmpeg")
    if not target.exists() or target.stat().st_size != source.stat().st_size:
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            # A hard link avoids copying thirty megabytes a second time.
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    return str(target_dir)


def ytdlp() -> str:
    exe = pathlib.Path(sys.executable).parent / "Scripts" / "yt-dlp.exe"
    if exe.exists():
        return str(exe)
    found = shutil.which("yt-dlp")
    if not found:
        raise SystemExit("找不到 yt-dlp，先跑：pip install yt-dlp")
    return found


def video_id(text: str) -> str:
    """Accept a BV id, an av id, or a full URL."""
    m = re.search(r"(BV[0-9A-Za-z]{10})", text)
    if m:
        return m.group(1)
    m = re.search(r"av(\d+)", text, re.I)
    if m:
        return f"av{m.group(1)}"
    return text.strip()


def fetch_info(target: str, cookies: str | None = None) -> dict:
    """Title and duration, taken through yt-dlp.

    The plain API endpoint answers 412 to anything that does not look like a
    real browser session, and yt-dlp already deals with that, so the metadata
    comes from the same fetch path as the media.
    """
    target_id = video_id(target)
    url = f"https://www.bilibili.com/video/{target_id}"
    cmd = [ytdlp(), "--no-warnings", "--no-playlist", "--skip-download",
           "--dump-single-json", "--ffmpeg-location", ffmpeg_dir()]
    cmd += cookie_args(cookies)
    cmd.append(url)

    result = subprocess.run(cmd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=180)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        raise SystemExit(f"取视频信息失败：{detail[-1] if detail else '未知原因'}")

    try:
        data = json.loads(result.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as error:
        raise SystemExit(f"解析视频信息失败：{error}")

    return {
        "title": data.get("title", ""),
        "cid": data.get("cid"),
        "duration": int(data.get("duration") or 0),
        "has_subs": bool(data.get("subtitles") or data.get("automatic_captions")),
    }


def cookie_args(cookies: str | None) -> list[str]:
    """Turn the cookie option into yt-dlp flags.

    A value like `edge`, `chrome`, `firefox` reads the browser profile
    directly, which is the least fiddly way to satisfy Bilibili's checks.
    Anything else is treated as a path to a Netscape cookie file.
    """
    if not cookies:
        return []
    if cookies.lower() in {"edge", "chrome", "firefox", "chromium", "brave"}:
        return ["--cookies-from-browser", cookies.lower()]
    return ["--cookies", cookies]


def download(url: str, workdir: pathlib.Path, cookies: str | None) -> pathlib.Path:
    """Download the best audio-only stream and return its path."""
    out = workdir / "audio.%(ext)s"
    cmd = [
        ytdlp(), "--no-warnings", "--no-playlist",
        "--ffmpeg-location", ffmpeg_dir(),
        "-f", "30280/30232/bestaudio",   # 30280 is the 192k AAC track
        "-o", str(out),
        "--print", "after_move:filepath",
    ]
    cmd += cookie_args(cookies)
    cmd.append(url)

    result = subprocess.run(cmd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=900)
    if result.returncode != 0:
        raise SystemExit(f"下载音轨失败：{(result.stderr or result.stdout)[-400:]}")

    files = [p for p in workdir.glob("audio.*") if p.suffix not in (".part", ".ytdl")]
    if not files:
        raise SystemExit("下载完成但找不到音频文件")
    return max(files, key=lambda p: p.stat().st_size)


def download_subs(url: str, workdir: pathlib.Path, cookies: str | None) -> list[pathlib.Path]:
    """Download every subtitle track the video offers, plus the AI ones."""
    cmd = [
        ytdlp(), "--no-warnings", "--no-playlist", "--skip-download",
        "--ffmpeg-location", ffmpeg_dir(),
        "--write-subs", "--write-auto-subs", "--sub-langs", "all",
        "--sub-format", "srt/json3/best",
        "--convert-subs", "srt",
        "-o", str(workdir / "sub"),
    ]
    cmd += cookie_args(cookies)
    cmd.append(url)

    result = subprocess.run(cmd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=600)
    subs = sorted(p for p in workdir.glob("sub*") if p.suffix in (".srt", ".json"))
    if not subs and result.returncode != 0:
        print(f"  字幕下载提示：{(result.stderr or '')[-200:].strip()}")
    return subs


def to_wav16k(source: pathlib.Path, dest: pathlib.Path) -> bool:
    """Whisper wants 16 kHz mono, and the m4a track has to be decoded first."""
    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return result.returncode == 0 and dest.exists()


def transcribe(source: pathlib.Path, workdir: pathlib.Path,
               model_size: str = "small", language: str = "zh") -> list[dict]:
    """Turn the track into timed segments with faster-whisper.

    The GPU is used when the runtime can provide it; a 6 GB card holds the small
    and medium models comfortably. Each segment carries word-level timings, and
    the segment start and end are what the cutter needs.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise SystemExit(
            "需要 faster-whisper 才能对无字幕视频转写，先跑：pip install faster-whisper"
        ) from error

    wav = workdir / "asr-16k.wav"
    print("  转成 16 kHz 单声道…")
    if not to_wav16k(source, wav):
        raise SystemExit("音频解码失败，ffmpeg 处理不了这个音轨")

    device, compute = "cuda", "float16"
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() < 1:
            device, compute = "cpu", "int8"
    except Exception:
        device, compute = "cpu", "int8"

    print(f"  载入 whisper-{model_size}（{device}/{compute}）…")
    model = WhisperModel(model_size, device=device, compute_type=compute)

    print("  转写中…")
    segments, info = model.transcribe(
        str(wav),
        language=language,
        vad_filter=True,             # skip silence instead of hallucinating on it
        vad_parameters={"min_silence_duration_ms": 400},
        beam_size=5,
        condition_on_previous_text=False,
    )

    cues = []
    for segment in segments:
        text = "".join(str(segment.text).split())
        if not text:
            continue
        cues.append({
            "start": round(float(segment.start), 2),
            "end": round(float(segment.end), 2),
            "text": text,
            "no_speech": round(float(getattr(segment, "no_speech_prob", 0.0)), 3),
        })

    # Whisper occasionally attaches words to a silent stretch; those cues carry
    # little speech and would poison a clone.
    cues = [c for c in cues if c.pop("no_speech", 0.0) < 0.6]
    print(f"  转写完成：{len(cues)} 段，语言 {info.language}（置信度 {info.language_probability:.2f}）")
    return cues


def parse_srt(path: pathlib.Path) -> list[dict]:
    """Cue list as (start, end, text)."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    cues = []
    pattern = re.compile(
        r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*\n(.*?)(?=\n\s*\n|\Z)",
        re.S,
    )
    for m in pattern.finditer(raw):
        start = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000
        end = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000
        text = re.sub(r"<[^>]+>", "", m.group(9))
        text = " ".join(text.split())
        if text and end > start:
            cues.append({"start": start, "end": end, "text": text})
    return cues


def parse_bili_json(path: pathlib.Path) -> list[dict]:
    """Bilibili's own subtitle JSON, when that format is what came down."""
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    body = data.get("body") or []
    cues = []
    for item in body:
        text = " ".join(str(item.get("content", "")).split())
        start, end = float(item.get("from", 0)), float(item.get("to", 0))
        if text and end > start:
            cues.append({"start": start, "end": end, "text": text})
    return cues


def group_cues(cues: list[dict], target: float = TARGET_CLIP,
               limit: float = MAX_CLIP) -> list[dict]:
    """Join consecutive cues into clips long enough to clone from.

    Cues are joined in order, so the text of a group always matches the audio
    of that group. A group is closed once it reaches the target length, which
    keeps the audio and its transcript aligned without any guessing.
    """
    groups, current = [], []
    for cue in cues:
        if cue["end"] - cue["start"] < MIN_CUE:
            continue
        current.append(cue)
        span = current[-1]["end"] - current[0]["start"]
        if span >= target:
            groups.append(current)
            current = []
    if current:
        span = current[-1]["end"] - current[0]["start"]
        if span >= MIN_CLIP:
            groups.append(current)
        elif groups:
            # A short tail is appended to the previous group when it fits.
            tail = current
            merged_span = tail[-1]["end"] - groups[-1][0]["start"]
            if merged_span <= limit:
                groups[-1] = groups[-1] + tail

    clips = []
    for group in groups:
        start = group[0]["start"]
        end = group[-1]["end"]
        span = end - start
        if span < MIN_CLIP or span > limit:
            continue
        text = "".join(c["text"] for c in group).strip()
        if len(text) < 8:
            continue
        clips.append({"start": start, "end": end, "seconds": round(span, 2), "text": text})
    return clips


def cut_audio(source: pathlib.Path, clip: dict, dest: pathlib.Path) -> bool:
    """Cut one span out of the track as 24 kHz mono WAV."""
    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{clip['start']:.3f}", "-to", f"{clip['end']:.3f}",
        "-i", str(source),
        "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
        str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    return result.returncode == 0 and dest.exists() and dest.stat().st_size > 1024


def create_voice(name: str, audio: pathlib.Path, text: str,
                 language: str = "zh",
                 reader: str = "http://127.0.0.1:8765") -> dict:
    """Hand the pair to the reader, which stores it for both providers."""
    import base64
    body = json.dumps({
        "name": name,
        "transcript": text,
        # The clip's own language, so the service does not assume Chinese.
        "language": language,
        "audioBase64": base64.b64encode(audio.read_bytes()).decode("ascii"),
    }).encode()
    req = urllib.request.Request(
        f"{reader}/api/custom-voices", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        return {"error": error.read().decode("utf-8", "replace")[:300]}


def main() -> int:
    parser = argparse.ArgumentParser(description="从 B 站视频生成音色样本")
    parser.add_argument("--url", required=True, help="视频链接或 BV 号")
    parser.add_argument("--name", help="音色名字（省了就只导出样本）")
    parser.add_argument("--cookies",
                        help="取字幕需要：填 edge/chrome/firefox 直接读浏览器，或给 cookies.txt 路径")
    parser.add_argument("--reader", default="http://127.0.0.1:8765")
    parser.add_argument("--dry-run", action="store_true", help="只列出能切出的片段")
    parser.add_argument("--create", action="store_true", help="切完直接创建音色")
    parser.add_argument("--max-clips", type=int, default=3, help="最多导出几个候选")
    parser.add_argument("--asr", action="store_true",
                        help="视频没有字幕时，用语音识别从音轨生成文本")
    parser.add_argument("--asr-model", default="small",
                        choices=["tiny", "base", "small", "medium", "large-v3"],
                        help="语音识别模型，越大越准也越慢")
    parser.add_argument("--lang", default="zh", help="识别语言")
    args = parser.parse_args()

    target = video_id(args.url)
    print(f"视频: {target}")

    info = fetch_info(target, args.cookies)
    print(f"标题: {info['title'][:60]}")
    print(f"时长: {info['duration']} 秒")
    print("字幕:", "有" if info.get("has_subs") else "无（可试 --cookies 后重跑）")

    work = pathlib.Path(tempfile.mkdtemp(prefix="bili-"))
    try:
        page_url = f"https://www.bilibili.com/video/{target}"

        print("\n[1/3] 下载音轨…")
        audio = download(page_url, work, args.cookies)
        print(f"  {audio.name}  {audio.stat().st_size / 1024 / 1024:.1f} MB")

        print("[2/3] 取文本…")
        subs = download_subs(page_url, work, args.cookies)
        cues: list[dict] = []

        if subs:
            print("  字幕: " + ", ".join(p.name for p in subs))
            for sub in subs:
                cues.extend(parse_srt(sub) if sub.suffix == ".srt" else parse_bili_json(sub))
            cues.sort(key=lambda c: c["start"])
            print(f"  共 {len(cues)} 条字幕")
        elif args.asr:
            print("  没有字幕轨，改用语音识别…")
            cues = transcribe(audio, work, args.asr_model, args.lang)
        else:
            print("  这个视频没有 CC 字幕轨。")
            print("  加 --asr 用语音识别直接从音轨生成文本：")
            print(f"    python bili_voice.py --url {target} --asr")
            print("  音轨已下好，位置：", audio)
            return 2

        clips = group_cues(cues)
        print(f"\n[3/3] 可切出 {len(clips)} 段合格样本")
        if not clips:
            print("  没有长度合适的片段，换一个字幕更密的视频")
            return 3

        outdir = OUT_ROOT / re.sub(r"[^\w\-]", "_", target)
        outdir.mkdir(parents=True, exist_ok=True)

        made = []
        for index, clip in enumerate(clips[: args.max_clips], 1):
            wav = outdir / f"clip-{index:02d}.wav"
            if not cut_audio(audio, clip, wav):
                print(f"  第 {index} 段切分失败")
                continue
            (outdir / f"clip-{index:02d}.txt").write_text(clip["text"], encoding="utf-8")
            made.append((wav, clip))
            print(f"  clip-{index:02d}.wav  {clip['seconds']:.1f}s  {len(clip['text'])} 字")
            print(f"    {clip['text'][:56]}")

        (outdir / "clips.json").write_text(
            json.dumps([{**c, "file": f"clip-{i:02d}.wav"}
                        for i, (_, c) in enumerate(made, 1)],
                       ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"\n输出目录: {outdir}")

        if args.dry_run or not made:
            return 0

        if args.create:
            if not args.name:
                print("加了 --create 就要给 --name")
                return 1
            wav, clip = made[0]
            print(f"\n创建音色「{args.name}」…")
            result = create_voice(args.name, wav, clip["text"], args.lang, args.reader)
            print("  本地:", result.get("local") or "可用")
            print("  云端:", result.get("cloud") or "已登记")

        return 0
    finally:
        if not args.dry_run:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
