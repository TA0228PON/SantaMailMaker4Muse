#!/usr/bin/env python3
"""Transcribe local audio in Japanese with faster-whisper and emit JSON lines."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys

from santa_generate import JobError, asr_model_path, reading_converter, score, serve_worker


def load_wav_16k(path):
    """Decode and resample audio with FFmpeg before passing samples to Whisper."""
    import numpy as np

    local = Path(path).resolve()
    if not local.is_file():
        raise JobError("ASR 用のローカル音声ファイルが見つかりません")
    try:
        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(local), "-map", "0:a:0", "-ac", "1",
             "-ar", "16000", "-f", "f32le", "pipe:1"],
            stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise JobError("ASR 用の音声デコードがタイムアウトしました",
                       reason="command_timeout", retryable=True) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise JobError("ffmpeg で ASR 用の音声を読み込めません") from exc
    if not decoded.stdout:
        raise JobError("ASR 用の音声にサンプルがありません")
    return np.frombuffer(decoded.stdout, dtype="<f4")


def initialize(*, for_scoring=False):
    model_path = asr_model_path()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from faster_whisper import WhisperModel

    if for_scoring:
        reading_converter()
    model = WhisperModel(str(model_path), device="cpu", compute_type="int8", local_files_only=True)

    def transcribe(request):
        path = request["path"]
        segments, info = model.transcribe(
            load_wav_16k(path), language="ja", beam_size=5, vad_filter=True,
            condition_on_previous_text=False,
        )
        segments = [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in segments
        ]
        transcript = "".join(segment["text"] for segment in segments)
        if "expected" in request:
            return {"score": score(request["expected"], transcript)}
        return {"file": path, "duration": info.duration, "text": transcript, "segments": segments}

    return transcribe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help="標準入出力で JSON Lines を使う")
    parser.add_argument("paths", nargs="*", metavar="FILE")
    args = parser.parse_args(argv)
    if args.worker:
        if args.paths:
            parser.error("--worker とファイル引数は併用できません")
        return serve_worker(lambda: initialize(for_scoring=True))
    if not args.paths:
        parser.error("音声ファイルを指定してください")
    try:
        with redirect_stdout(sys.stderr):
            transcribe = initialize()
        for path in args.paths:
            with redirect_stdout(sys.stderr):
                result = transcribe({"path": path})
            print(json.dumps(result, ensure_ascii=False), flush=True)
    except JobError as exc:
        print(f"ERROR 2 {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR 2 ASR の処理エラー（{type(exc).__name__}）", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
