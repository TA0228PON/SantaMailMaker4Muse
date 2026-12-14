#!/usr/bin/env python3
"""Transcribe WAV files with faster-whisper (Japanese) and print JSON lines.

Usage:
  python asr_transcribe.py file1.wav [file2.wav ...]

Environment:
  ASR_MODEL  Hugging Face model id (default: Systran/faster-whisper-medium)

Run this with the Python of the ASR venv (where faster-whisper is installed).
"""
import json
import os
import sys
import wave

import numpy as np
from faster_whisper import WhisperModel


def load_wav_16k(path):
    """Load a WAV file as 16 kHz mono float32 (no ffmpeg dependency)."""
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        raw = w.readframes(n)
    if sw == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        target = int(round(len(audio) * 16000 / sr))
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target), np.arange(len(audio)), audio
        ).astype(np.float32)
    return audio


def main():
    if len(sys.argv) < 2:
        print("usage: asr_transcribe.py file.wav [...]", file=sys.stderr)
        return 2
    model_id = os.environ.get("ASR_MODEL", "Systran/faster-whisper-medium")
    model = WhisperModel(model_id, device="cpu", compute_type="int8")
    for path in sys.argv[1:]:
        segments, info = model.transcribe(
            load_wav_16k(path),
            language="ja",
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        segs = [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in segments
        ]
        print(
            json.dumps(
                {
                    "file": path,
                    "duration": info.duration,
                    "text": "".join(s["text"] for s in segs),
                    "segments": segs,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
