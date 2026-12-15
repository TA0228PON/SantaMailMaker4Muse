#!/usr/bin/env python3
"""Generate Santa audio one sentence at a time, with continuation and ASR checks."""

import argparse
from collections import Counter
from contextlib import contextmanager
import difflib
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave

SCRIPT = Path(__file__).resolve()
DEFAULT_VOICE = {
    "pitch": 1.1225,  # 半音2つ分
    "formant": "shifted",
    "duration_scale": 1.25,
    "style_caption": (
        "優しいおじいさんのように、温かく穏やかに、ゆっくり間を取りながら、"
        "怖くない優しい笑い声で、子どもに優しく語りかける"
    ),
    "seed_base": 42,
}
ASR_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
SEED_COUNT = 6
MAX_SENTENCE = 40
MAX_TOTAL = 200
TTS_TIMEOUT = 15 * 60
ASR_TIMEOUT = 5 * 60
FFMPEG_TIMEOUT = 120
STOP = re.compile(r"[。！？!?．…]+(?:[^\S\r\n]*[」』）)】〉》］\]])*")
QUOTED_PHRASE = re.compile(r"\s*(?:って|など|と|は|が|を|に|へ|で|の|も)")
LAUGH = "ホウホウホウ"


class JobError(RuntimeError):
    def __init__(self, message, code=2):
        super().__init__(message)
        self.code = code


class WorkerError(RuntimeError):
    """A worker failed while handling a request."""


def santa_home():
    return Path(os.environ.get("SANTA_HOME", "~/workspace/santa-voice")).expanduser().absolute()


def local_path(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


def asr_model_path():
    model = local_path("ASR_MODEL", santa_home() / "models/faster-whisper-medium")
    missing = [name for name in ASR_FILES if not (model / name).is_file()]
    if missing:
        raise JobError(f"ローカル ASR モデルの不足ファイル {'、'.join(missing)}（SKILL.md 2節）")
    return model


def text_lines(text):
    text = re.sub(r"ホッ(?:ホッ)+ホ?ー*", LAUGH, text)
    return [line.strip() for line in text.splitlines()]


def has_reading(text):
    return any(unicodedata.category(char).startswith(("L", "N")) for char in text)


def split_lines(lines):
    parts = []
    gap = 0.0
    for line in lines:
        if not line:
            if parts:
                gap = 0.8
            continue
        start = 0
        for end in STOP.finditer(line):
            stop = end.end()
            # 引用に続く助詞は引用と同じ文に残す。
            if end.group()[-1] in "」』）)】〉》］]" and QUOTED_PHRASE.match(line, stop):
                continue
            sentence = line[start:stop].strip()
            if has_reading(sentence):
                parts.append((sentence, gap))
                gap = 0.4
                start = stop
        sentence = line[start:].strip()
        if has_reading(sentence):
            parts.append((sentence, gap))
            gap = 0.4
    return parts


def split_sentences(text):
    """区切った文と直前の無音秒数を (文, 秒数) の組で返す。"""
    return split_lines(text_lines(text))


def check_text(text):
    lines = text_lines(text)
    parts = split_lines(lines)
    total = sum(map(len, lines))
    errors = []
    if not parts:
        errors.append("読み上げる文章を入力してください")
    for index, (sentence, _) in enumerate(parts, 1):
        if len(sentence) > MAX_SENTENCE:
            errors.append(f"{index}文目が{MAX_SENTENCE}文字を超えています（{len(sentence)}文字）")
    if total > MAX_TOTAL:
        errors.append(f"全体が{MAX_TOTAL}文字を超えています（{total}文字）")
    return parts, {"sentences": [sentence for sentence, _ in parts], "total": total, "errors": errors}


@lru_cache(maxsize=1)
def reading_converter():
    from pykakasi import kakasi

    return kakasi()


def norm(text):
    text = unicodedata.normalize("NFKC", text)
    reading = "".join(piece["kana"] for piece in reading_converter().convert(text))
    reading = "".join(char for char in reading if unicodedata.category(char).startswith(("L", "N")))
    # 表記ゆれだけをそろえ、笑いが2組聞こえた場合も照合で検出できるようにする。
    return re.sub(r"(?:ホウ|ホー){3}", LAUGH, reading.casefold())


def score(sentence, transcript):
    ref, heard = norm(sentence), norm(transcript)

    def triples(text):
        return Counter(text[i:i + 3] for i in range(len(text) - 2))

    expected_counts = triples(ref)
    duplicate = any(
        0 < expected_counts[chunk] < count and heard.count(chunk) > ref.count(chunk)
        for chunk, count in triples(heard).items()
    )
    similarity = difflib.SequenceMatcher(None, ref, heard, autojunk=False).ratio() if ref else 0.0
    return {
        "sim": similarity,
        "len_ratio": len(heard) / max(len(ref), 1),
        "duplicate": duplicate,
        "reading_length": len(ref),
    }


def acceptable(result, *, whole=False):
    if result["reading_length"] <= 3:
        return result["sim"] == 1.0
    sim, shortest = (0.85, 0.85) if whole else (0.75, 0.7)
    return (
        not result["duplicate"]
        and result["sim"] >= sim
        and shortest <= result["len_ratio"] <= 1.15
    )


def serve_worker(initialize):
    """Serve one JSON response per request, with stdout reserved for the protocol."""
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as replies:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def reply(data):
            print(json.dumps(data, ensure_ascii=False), file=replies, flush=True)

        try:
            handle = initialize()
        except Exception as exc:
            reply({"ok": False, "error": type(exc).__name__})
            return 2
        reply({"ok": True})
        for line in sys.stdin:
            try:
                result = handle(json.loads(line))
                reply({"ok": True, **result})
            except Exception as exc:
                reply({"ok": False, "error": type(exc).__name__})
    return 0


def tts_worker(model, codec):
    def initialize():
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, save_wav

        runtime = InferenceRuntime.from_key(
            RuntimeKey(checkpoint=model, codec_repo=codec, model_device="cpu", codec_device="cpu")
        )

        def generate(request):
            output = request.pop("output")
            result = runtime.synthesize(SamplingRequest(**request), log_fn=None)
            save_wav(output, result.audio, result.sample_rate)
            return {}

        return generate

    return serve_worker(initialize)


class JsonWorker:
    def __init__(self, label, command, timeout, **options):
        self.label = label
        self.command = command
        self.timeout = timeout
        self.options = options
        self.proc = None

    def exchange(self, request=None):
        deadline = time.monotonic() + self.timeout
        if request is not None:
            pending = memoryview((json.dumps(request) + "\n").encode("utf-8"))
            fd = self.proc.stdin.fileno()
            while pending:
                if not select.select([], [fd], [], max(0, deadline - time.monotonic()))[1]:
                    raise TimeoutError
                try:
                    pending = pending[os.write(fd, pending):]
                except BlockingIOError:
                    continue
        fd = self.proc.stdout.fileno()
        chunks = bytearray()
        while True:
            if not select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError
            chunks.extend(chunk)
            if chunk.endswith(b"\n"):
                break
        response = json.loads(chunks)
        if not isinstance(response, dict) or type(response.get("ok")) is not bool:
            raise ValueError("invalid worker response")
        if not response["ok"]:
            error = response.get("error", "")
            reason = error if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", str(error)) else "WorkerError"
            raise WorkerError(f"{self.label} の処理エラー（{reason}）")
        return response

    def start(self):
        if self.proc is not None:
            return
        try:
            self.proc = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, start_new_session=True, **self.options,
            )
            os.set_blocking(self.proc.stdin.fileno(), False)
            self.exchange()
        except (OSError, EOFError, ValueError, WorkerError, KeyboardInterrupt) as exc:
            self.close(force=True)
            if isinstance(exc, KeyboardInterrupt):
                raise
            detail = str(exc) if isinstance(exc, WorkerError) else type(exc).__name__
            raise JobError(f"{self.label} の起動に失敗しました（{detail}）。SKILL.md の導入手順を確認してください") from exc

    def request(self, **request):
        self.start()
        try:
            return self.exchange(request)
        except (OSError, EOFError, ValueError) as exc:
            self.close(force=True)
            reason = "タイムアウト" if isinstance(exc, TimeoutError) else "ワーカーとの通信エラー"
            raise WorkerError(f"{self.label} の{reason}") from exc

    def close(self, *, force=False):
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        proc.stdin.close()
        try:
            if not force:
                proc.wait(timeout=1)
                return
        except subprocess.TimeoutExpired:
            pass
        finally:
            proc.stdout.close()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def command_output(command, timeout):
    try:
        return subprocess.run(
            command, check=True, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=timeout,
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise JobError(f"{Path(command[0]).name} がタイムアウトしました（{timeout}秒）") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise JobError(f"{Path(command[0]).name} の実行に失敗しました。SKILL.md 1節を確認してください") from exc


def check_ffmpeg():
    filters = command_output(["ffmpeg", "-hide_banner", "-filters"], 10)
    missing = {"rubberband", "loudnorm", "silenceremove"} - set(filters.split())
    if missing:
        raise JobError(f"ffmpeg に必要なフィルタがありません（{'、'.join(sorted(missing))}）")
    encoders = command_output(["ffmpeg", "-hide_banner", "-encoders"], 10)
    if "aac" not in encoders.split():
        raise JobError("ffmpeg に AAC エンコーダーがありません")


def read_voice(args):
    path = santa_home() / "voice.json"
    settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(settings, dict) or settings.keys() - DEFAULT_VOICE.keys():
        raise JobError("voice.json の項目を確認してください")
    voice = DEFAULT_VOICE | settings
    for name in DEFAULT_VOICE:
        value = getattr(args, name)
        if value is not None:
            voice[name] = value
    for name in ("pitch", "duration_scale"):
        value = voice[name]
        if type(value) not in (float, int) or not 0 < value <= sys.float_info.max:
            raise JobError(f"{name} は正の有限数にしてください")
    if not isinstance(voice["style_caption"], str) or not voice["style_caption"].strip():
        raise JobError("style_caption は空でない文字列にしてください")
    if voice["formant"] not in ("shifted", "preserved"):
        raise JobError("formant は shifted または preserved にしてください")
    if type(voice["seed_base"]) is not int or not 0 <= voice["seed_base"] <= (2**63 - SEED_COUNT):
        raise JobError("seed_base が範囲外です")
    return voice


@contextmanager
def staged_file(path):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=path.suffix)
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    with staged_file(path) as temporary:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)


@contextmanager
def lock_work(work):
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise JobError("同じ作業フォルダで別の処理が実行中です") from exc
        yield


def fingerprint(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def wav_digest(path):
    """Return a digest of a complete, nonempty PCM WAV."""
    try:
        with wave.open(str(path), "rb") as audio:
            count = audio.getnframes()
            if not count:
                return None
            audio.setpos(count - 1)
            if len(audio.readframes(1)) != audio.getsampwidth() * audio.getnchannels():
                return None
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    except (OSError, EOFError, wave.Error):
        return None


class Generator:
    def __init__(self, work, voice):
        self.work = work
        self.voice = voice
        home = santa_home()
        irodori = local_path("IRODORI_DIR", home / "irodori-tts")
        model = local_path("MODEL_PATH", home / "models/irodori-v5-small-mf/model.safetensors")
        codec = local_path("CODEC_PATH", home / "models/codec/weights.pth")
        self.ref = local_path("REF_WAV", SCRIPT.parent.parent / "assets/santa-ref.wav")
        asr_model = asr_model_path()
        files = [
            irodori / "irodori_tts/inference_runtime.py",
            model, model.parent / "tokenizer/tokenizer.json",
            model.parent / "tokenizer/tokenizer_config.json", codec, self.ref,
            *(asr_model / name for name in ASR_FILES),
        ]
        for path in files:
            if not path.is_file():
                raise JobError(f"必要なファイルが見つかりません（{path.name}）。SKILL.md を確認してください")
        self.inputs = [fingerprint(path) for path in files]
        default_python = home / "asr-venv/bin/python"
        asr_python = os.environ.get(
            "ASR_PYTHON", str(default_python) if default_python.is_file() else sys.executable
        )
        asr_python = shutil.which(os.path.expanduser(asr_python))
        if asr_python is None:
            raise JobError("ASR 環境の Python が見つかりません。SKILL.md 2節を確認してください")
        uv = shutil.which(os.path.expanduser(os.environ.get("UV_BIN", "uv")))
        if uv is None:
            raise JobError("uv が見つかりません。SKILL.md 1節を確認してください")
        command_output([uv, "--version"], 10)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
        # スクリプトは上流ディレクトリの外にあるため、上流のソースの場所を明示する。
        tts_env = dict(env, PYTHONPATH=str(irodori), UV_OFFLINE="1")
        self.tts = JsonWorker(
            "TTS", [os.path.abspath(uv), "run", "--no-sync",
                    "python", str(SCRIPT), "--tts-worker", str(model), str(codec)],
            TTS_TIMEOUT, cwd=irodori, env=tts_env,
        )
        self.asr = JsonWorker(
            "ASR", [asr_python, str(SCRIPT.with_name("asr_transcribe.py")), "--worker"],
            ASR_TIMEOUT, env=dict(env, ASR_MODEL=str(asr_model)),
        )

    def generate_part(self, index, sentence, previous, previous_text):
        context = wav_digest(previous) if previous is not None else "first"
        if context is None:
            raise JobError("continuation に使う直前の WAV を読み取れません")
        cache = self.work / "candidates" / f"part{index}-{context}"
        cache.mkdir(parents=True, exist_ok=True)
        candidates = []
        for seed in range(self.voice["seed_base"], self.voice["seed_base"] + SEED_COUNT):
            candidate = cache / f"seed{seed}.wav"
            entry = {"seed": seed}
            candidates.append(entry)
            try:
                if not wav_digest(candidate):
                    with staged_file(candidate) as temporary:
                        self.tts.request(
                            text=sentence, ref_wav=str(self.ref),
                            style_caption=self.voice["style_caption"],
                            duration_scale=self.voice["duration_scale"], num_steps=4, seed=seed,
                            output=str(temporary),
                            continuation_wav=str(previous) if previous is not None else None,
                            original_text=previous_text,
                        )
                        if not wav_digest(temporary):
                            raise WorkerError("TTS が完全な WAV を返しませんでした")
                        os.replace(temporary, candidate)
                entry["score"] = self.asr.request(path=str(candidate), expected=sentence)["score"]
            except WorkerError as exc:
                entry["error"] = str(exc)
                continue
            if acceptable(entry["score"]):
                adopted = self.work / f"part{index}.wav"
                with staged_file(adopted) as temporary:
                    shutil.copyfile(candidate, temporary)
                    os.replace(temporary, adopted)
                return adopted, candidates
        return None, candidates


def join(parts, work, voice, out):
    """Trim each part, insert the planned gaps, then adjust pitch and loudness."""
    inputs, filters, labels = [], [], []
    for index, (path, _) in enumerate(parts):
        trimmed = work / f"part{index + 1}-trim.wav"
        command_output(
            ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-af",
             "silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.05,"
             "areverse,silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.05,areverse",
             "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(trimmed)],
            FFMPEG_TIMEOUT,
        )
        inputs += ["-i", str(trimmed)]
        labels.append(f"[{index}:a]")
        if index + 1 < len(parts):
            # 次の文の直前に、通常は0.4秒、空行を挟んだ場合は0.8秒入れる。
            gap = parts[index + 1][1]
            filters.append(f"anullsrc=r=48000:cl=mono:d={gap}[g{index}]")
            labels.append(f"[g{index}]")
    filters.append(
        "".join(labels)
        + f"concat=n={len(labels)}:v=0:a=1,"
        + f"rubberband=pitch={voice['pitch']}:formant={voice['formant']},"
        + "loudnorm=I=-14:TP=-1.5:LRA=11[out]"
    )
    command_output(
        ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(filters),
         "-map", "[out]", "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(out)],
        FFMPEG_TIMEOUT,
    )


def publish_audio(wav, out):
    compressed = out.with_suffix(".m4a")
    with staged_file(compressed) as temporary:
        command_output(
            ["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "aac", "-b:a", "128k", str(temporary)],
            FFMPEG_TIMEOUT,
        )
        os.replace(temporary, compressed)
        os.replace(wav, out)


def generate_letter(work, voice, parts, out):
    generator = Generator(work, voice)
    meta = {
        "version": 1,
        "parts": [list(part) for part in parts],
        "voice": voice,
        "inputs": generator.inputs,
    }
    meta_path = work / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise JobError("作業フォルダの文章または設定が異なります。別の --work-dir を指定してください")
    elif any(path.name != ".lock" and not path.match(".meta-*.json") for path in work.iterdir()):
        raise JobError("作業フォルダに対応する meta.json がありません。別の --work-dir を指定してください")
    else:
        write_json(meta_path, meta)

    adopted_file = work / "adopted.json"
    adopted_file.unlink(missing_ok=True)
    log = {"parts": []}
    start = time.monotonic()
    accepted = []
    previous = previous_text = None
    try:
        # 照合環境の起動も生成前に確かめる。両ワーカーに同時に仕事を送らない。
        generator.asr.start()
        for index, (sentence, gap) in enumerate(parts, 1):
            adopted, candidates = generator.generate_part(index, sentence, previous, previous_text)
            log["parts"].append({"part": index, "candidates": candidates})
            if adopted is None:
                if any("score" in entry for entry in candidates):
                    raise JobError(f"{index}文目に照合を通過した候補がありません", 3)
                raise JobError(f"{index}文目の生成または照合を実行できません（{candidates[-1]['error']}）")
            accepted.append((adopted, gap))
            previous, previous_text = adopted, sentence
        write_json(adopted_file, [wav_digest(path) for path, _ in accepted])
        generator.tts.close()
        with staged_file(out) as temporary:
            join(accepted, work, voice, temporary)
            result = generator.asr.request(path=str(temporary), expected="\n".join(s for s, _ in parts))
            log["whole_score"] = result["score"]
            if not acceptable(result["score"], whole=True):
                review = work / "review.wav"
                with staged_file(review) as staged_review:
                    shutil.copyfile(temporary, staged_review)
                    os.replace(staged_review, review)
                raise JobError("完成音声が全体照合に通りません。作業フォルダの review.wav を確認してください", 4)
            publish_audio(temporary, out)
    except WorkerError as exc:
        raise JobError(str(exc)) from exc
    finally:
        generator.tts.close()
        generator.asr.close()
        log["total_time"] = round(time.monotonic() - start, 1)
        write_json(work / "log.json", log)


def rejoin(work, voice, out, parts):
    meta_path = work / "meta.json"
    adopted_file = work / "adopted.json"
    if not meta_path.is_file() or not adopted_file.is_file():
        raise JobError("再連結に使える採用済みパートがありません")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if parts is not None and [list(part) for part in parts] != meta["parts"]:
        raise JobError("入力文が採用済みパートと一致しません")
    accepted = [
        (work / f"part{index}.wav", gap) for index, (_, gap) in enumerate(meta["parts"], 1)
    ]
    digests = [wav_digest(path) for path, _ in accepted]
    if not digests or None in digests or digests != json.loads(adopted_file.read_text(encoding="utf-8")):
        raise JobError("採用済みパートの WAV に不足または変更があります")
    with staged_file(out) as temporary:
        join(accepted, work, voice, temporary)
        publish_audio(temporary, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="サンタの声を生成する")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="読み上げる文章")
    source.add_argument("--text-file", type=Path, help="読み上げる文章の UTF-8 ファイル")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="入力の事前確認を JSON で返す")
    mode.add_argument("--rejoin-only", action="store_true", help="採用済みパートで聞き比べ用の音声を作る")
    mode.add_argument("--tts-worker", nargs=2, metavar=("MODEL", "CODEC"), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help="出力 .wav（同じ名前の .m4a も生成）")
    parser.add_argument("--work-dir", type=Path, help="作業フォルダ（既定は出力名に -work を付けたフォルダ）")
    parser.add_argument("--pitch", type=float, help="ピッチ倍率")
    parser.add_argument("--formant", choices=("shifted", "preserved"), help="ピッチ補正時のフォルマント")
    parser.add_argument("--duration-scale", type=float, help="発話時間の倍率")
    parser.add_argument("--style-caption", help="話し方の指定")
    parser.add_argument("--seed-base", type=int, help="最初の候補の seed")
    args = parser.parse_args(argv)

    if args.tts_worker:
        return tts_worker(*args.tts_worker)

    parts = None
    try:
        if args.text is not None or args.text_file is not None:
            text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8-sig")
            parts, report = check_text(text)
        elif not args.rejoin_only:
            raise JobError("--text または --text-file が必要です")
        if args.check:
            print(json.dumps(report, ensure_ascii=False))
            return 2 if report["errors"] else 0
        if parts is not None and report["errors"]:
            raise JobError("。".join(report["errors"]))
        if args.out is None or args.out.suffix.lower() != ".wav":
            raise JobError("--out に .wav ファイルを指定してください")
        if args.rejoin_only and args.work_dir is None:
            raise JobError("--rejoin-only には --work-dir が必要です")
        if args.rejoin_only and any(
            getattr(args, name) is not None for name in ("duration_scale", "style_caption", "seed_base")
        ):
            raise JobError("速さ、話し方、seed を変更するときは新しく生成してください")
        out = args.out.resolve()
        work = (args.work_dir or out.with_name(out.stem + "-work")).resolve()
        if out.is_relative_to(work):
            raise JobError("出力 WAV は作業フォルダの外に指定してください")
        voice = read_voice(args)
        check_ffmpeg()
        out.parent.mkdir(parents=True, exist_ok=True)
        with lock_work(work):
            if args.rejoin_only:
                rejoin(work, voice, out, parts)
            else:
                generate_letter(work, voice, parts, out)
        print("PREVIEW" if args.rejoin_only else "DONE", flush=True)
        return 0
    except JobError as exc:
        message, code = str(exc), exc.code
    except (OSError, ValueError, KeyError, OverflowError) as exc:
        message, code = f"入力またはローカルファイルを処理できません（{type(exc).__name__}）", 2
    except KeyboardInterrupt:
        message, code = "処理が中断されました", 2
    if args.check:
        print(json.dumps({"sentences": [], "total": 0, "errors": [message]}, ensure_ascii=False))
    else:
        print(f"ERROR {code} {message}", file=sys.stderr, flush=True)
    return code


def stop_on_term(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_on_term)
    sys.exit(main())
