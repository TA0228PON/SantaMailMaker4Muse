#!/usr/bin/env python3
"""サンタの声を生成する（MF版・1文ずつ・continuation・ASR照合つき）。

使い方:
  python santa_generate.py --text-file letter.txt --out out/santa.wav
  python santa_generate.py --text "ホウホウホウ！メリークリスマス！" --out out/santa.wav

環境変数（未設定時は SANTA_HOME 配下の既定レイアウトを使う）:
  SANTA_HOME   作業ルート（既定: ~/workspace/santa-voice）
               配下に irodori-tts/ models/ out/ がある想定
  IRODORI_DIR  Irodori-TTS リポジトリ（既定: $SANTA_HOME/irodori-tts）
  MODEL_PATH   MF版 model.safetensors
               （既定: $SANTA_HOME/models/irodori-v5-small-mf/model.safetensors）
  CODEC_PATH   codec weights.pth（既定: $SANTA_HOME/models/codec/weights.pth）
  REF_WAV      声の見本（既定: このスクリプトの ../assets/santa-ref.wav）
  ASR_PYTHON   faster-whisper 入り venv の python
               （既定: $SANTA_HOME/asr-venv/bin/python、無ければ現在の python）
  UV_BIN       uv コマンド（既定: $SANTA_HOME/.tools-venv/bin/uv、無ければ PATH の uv）

方式（実測で確立。変えると品質が落ちる）:
  - 1文ずつ生成する。複数文を1回で生成すると言葉が二重になる。
  - 区切りは「。！？」と改行だけ。「、」では切らない。
  - パート2以降は直前パートを continuation として渡す。
  - --seconds で長さを固定しない（声質が変わる）。
  - 各パートを ASR で書き起こして照合し、崩れたら seed を変えて再生成。
  - 笑い声は「ホウホウホウ」に統一（「ホッホッホ」は怖い）。
  - 最後に全体へ半音2つ分ピッチ上げ（pitch=1.1225）と -14 LUFS 正規化を1回。
"""
import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time

STYLE = (
    "優しいおじいさんのように、温かく穏やかに、ゆっくり間を取りながら、"
    "怖くない優しい笑い声で、子どもに優しく語りかける"
)
SEEDS = [42, 43, 44, 45, 46, 47]
PITCH = "1.1225"  # 半音2つ分


def env_path(name, default):
    return os.path.expanduser(os.environ.get(name, default))


def split_sentences(text):
    """「。！？」と改行で区切る。空行は (文, 空行の後か) の印として残す。"""
    text = text.replace("ホッホッホッホー", "ホウホウホウ")
    text = re.sub(r"ホッ(?:ホッ)+ホ?", "ホウホウホウ", text)
    parts = []  # (sentence, gap_before_seconds)
    gap = 0.0
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            for m in re.finditer(r"[^。！？]+[。！？]?", line):
                s = m.group(0).strip()
                if s:
                    parts.append((s, gap))
                    gap = 0.4
        gap = 0.8  # 空行の境目は少し長く
    return parts


def norm(s):
    # 句読点を先に除く（笑い声が「ふっ、ふっ、ふっ」と書き起こされるため）
    s = re.sub(r"[\s、。！？!?・…〜\-「」『』]", "", s)
    s = re.sub(
        r"(?:ホウ|ほう|ホー|ほー|ホッ|ほっ|オー|おー|ふっ|ふー|ホ|ほ|ふ){2,}",
        "ホウホウホウ",
        s,
    )
    s = s.replace("良い子", "いい子").replace("ほしい", "欲しい").replace("まって", "待って")
    return s.replace("ー", "")


def score(sentence, transcript):
    t, ref = norm(transcript), norm(sentence)
    sim = difflib.SequenceMatcher(None, ref, t).ratio()
    len_ratio = len(t) / max(len(ref), 1)
    return {"sim": round(sim, 3), "len_ratio": round(len_ratio, 3)}


def acceptable(sc):
    return sc["sim"] >= 0.75 and 0.7 <= sc["len_ratio"] <= 1.3


class Generator:
    def __init__(self, args):
        home = env_path("SANTA_HOME", "~/workspace/santa-voice")
        self.irodori = env_path("IRODORI_DIR", os.path.join(home, "irodori-tts"))
        self.model = env_path(
            "MODEL_PATH", os.path.join(home, "models/irodori-v5-small-mf/model.safetensors")
        )
        self.codec = env_path("CODEC_PATH", os.path.join(home, "models/codec/weights.pth"))
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.ref = env_path("REF_WAV", os.path.join(script_dir, "..", "assets", "santa-ref.wav"))
        default_asr = os.path.join(home, "asr-venv/bin/python")
        self.asr_python = env_path(
            "ASR_PYTHON", default_asr if os.path.exists(default_asr) else sys.executable
        )
        default_uv = os.path.join(home, ".tools-venv/bin/uv")
        self.uv = env_path("UV_BIN", default_uv if os.path.exists(default_uv) else "uv")
        self.asr_script = os.path.join(script_dir, "asr_transcribe.py")
        self.work = os.path.abspath(args.work_dir)
        os.makedirs(self.work, exist_ok=True)
        self.env = dict(
            os.environ,
            NO_PROXY="localhost,127.0.0.1",
            no_proxy="localhost,127.0.0.1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        for label, path in [
            ("Irodori-TTS", self.irodori),
            ("MF model", self.model),
            ("codec", self.codec),
            ("ref wav", self.ref),
        ]:
            if not os.path.exists(path):
                raise SystemExit(f"{label} が見つかりません: {path}（SKILL.md の導入手順を確認）")

    def transcribe(self, path):
        r = subprocess.run(
            [self.asr_python, self.asr_script, path],
            capture_output=True, text=True, env=self.env,
        )
        if r.returncode != 0:
            raise RuntimeError(f"ASR failed: {r.stderr[-1000:]}")
        return json.loads(r.stdout.strip().splitlines()[-1])["text"]

    def generate_part(self, idx, sentence, prev_file, prev_sentence):
        candidates = []
        for seed in SEEDS:
            cand = os.path.join(self.work, f"part{idx + 1}-seed{seed}.wav")
            if not (os.path.exists(cand) and os.path.getsize(cand) > 10000):
                cmd = [
                    self.uv, "run", "--no-sync", "python", "infer.py",
                    "--checkpoint", self.model,
                    "--codec-repo", self.codec,
                    "--model-device", "cpu", "--codec-device", "cpu",
                    "--text", sentence,
                    "--ref-wav", self.ref,
                    "--style-caption", STYLE,
                    "--duration-scale", "1.25", "--num-steps", "4",
                    "--seed", str(seed), "--output-wav", cand,
                ]
                if prev_file:
                    cmd += ["--continuation-wav", prev_file, "--original-text", prev_sentence]
                print(f"--- part {idx + 1} seed {seed}: {sentence}", flush=True)
                r = subprocess.run(cmd, cwd=self.irodori, env=self.env,
                                   capture_output=True, text=True)
                if r.returncode != 0 or not os.path.exists(cand):
                    print("GEN FAILED", r.returncode, r.stderr[-2000:], flush=True)
                    candidates.append({"seed": seed, "error": True})
                    continue
            transcript = self.transcribe(cand)
            sc = score(sentence, transcript)
            entry = {"seed": seed, "file": cand, "transcript": transcript, "score": sc}
            candidates.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
            if acceptable(sc):
                adopted = os.path.join(self.work, f"part{idx + 1}.wav")
                shutil.copyfile(cand, adopted)
                return adopted, candidates
            print(f"part {idx + 1} seed {seed} 不採用、再生成", flush=True)
        return None, candidates

    def join(self, parts, out_path):
        """頭尾無音トリミング→無音ギャップ連結→ピッチ上げ＋loudnorm。"""
        trimmed = []
        for i, (path, _gap) in enumerate(parts):
            dst = os.path.join(self.work, f"part{i + 1}-trim.wav")
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", path, "-af",
                 "silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.05,"
                 "areverse,silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.05,areverse",
                 "-ar", "48000", "-sample_fmt", "s16", dst],
                check=True,
            )
            trimmed.append(dst)
        inputs, filters, labels = [], [], []
        for i, (dst, (_p, gap)) in enumerate(zip(trimmed, parts)):
            inputs += ["-i", dst]
            labels.append(f"[{i}:a]")
            if i + 1 < len(trimmed):
                g = parts[i + 1][1] or 0.4
                filters.append(f"anullsrc=r=48000:cl=mono:d={g}[g{i}]")
                labels.append(f"[g{i}]")
        filters.append(
            "".join(labels)
            + f"concat=n={len(labels)}:v=0:a=1,"
            + f"rubberband=pitch={PITCH},loudnorm=I=-14:TP=-1.5:LRA=11[out]"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", *inputs,
             "-filter_complex", ";".join(filters), "-map", "[out]",
             "-ar", "48000", "-sample_fmt", "s16", out_path],
            check=True,
        )


def main():
    ap = argparse.ArgumentParser(description="サンタの声を生成する")
    ap.add_argument("--text", help="読み上げる文章")
    ap.add_argument("--text-file", help="読み上げる文章のファイル")
    ap.add_argument("--out", required=True, help="出力 WAV")
    ap.add_argument("--work-dir", default="santa-work", help="パート保存先（再開用）")
    args = ap.parse_args()

    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        ap.error("--text か --text-file が必要です")

    sentences = split_sentences(text)
    if not sentences:
        raise SystemExit("文章が空です")
    for s, _ in sentences:
        if len(s) > 40:
            raise SystemExit(f"1文が40文字を超えています（{len(s)}文字）: {s}")
    if len(text) > 200:
        raise SystemExit(f"全体が200文字を超えています（{len(text)}文字）")

    gen = Generator(args)
    start = time.time()
    log = {"sentences": [s for s, _ in sentences], "parts": []}
    adopted_parts = []
    prev_file = prev_sentence = None
    for idx, (sentence, gap) in enumerate(sentences):
        adopted, candidates = gen.generate_part(idx, sentence, prev_file, prev_sentence)
        log["parts"].append({"part": idx + 1, "sentence": sentence, "candidates": candidates})
        if adopted is None:
            with open(os.path.join(gen.work, "log.json"), "w", encoding="utf-8") as f:
                json.dump(log, f, ensure_ascii=False, indent=2)
            raise SystemExit(f"パート{idx + 1}で採用できる候補がありませんでした: {sentence}")
        adopted_parts.append((adopted, gap))
        prev_file, prev_sentence = adopted, sentence

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    gen.join(adopted_parts, out_path)

    # 完成品全体のASR確認（重複・欠落チェック）
    whole = gen.transcribe(out_path)
    log["whole_transcript"] = whole
    log["total_time"] = round(time.time() - start, 1)
    with open(os.path.join(gen.work, "log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(f"DONE {out_path} total_time={log['total_time']}s", flush=True)
    print(f"全体書き起こし: {whole}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
