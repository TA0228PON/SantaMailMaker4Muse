#!/usr/bin/env python3
"""Generate Santa audio one sentence at a time, with continuation and ASR checks."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, suppress
import difflib
import errno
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
import uuid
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
MAX_PARTS = 20
JOB_TIMEOUT = 75 * 60
TTS_TIMEOUT = 15 * 60
ASR_TIMEOUT = 5 * 60
FFMPEG_TIMEOUT = 120
STOP = re.compile(r"[。！？!?．…]+(?:[^\S\r\n]*[」』）)】〉》］\]])*")
QUOTED_PHRASE = re.compile(
    r"\s*(?:(?:と|って)\s*(?:言った|言いました|言って|思った|思いました|聞いた|聞きました)"
    r"|と\s*(?:答えた|答えました|尋ねた|尋ねました|叫んだ|叫びました|書いた|書きました))"
)
LAUGH = "ホウホウホウ"
VERSION_SUFFIX = ".versions"
PREVIEW_SUFFIX = ".previews"


class JobError(RuntimeError):
    def __init__(self, message, code=2, *, reason="job_error", retryable=False, part=None):
        super().__init__(message)
        self.code = code
        self.reason = reason
        self.retryable = retryable
        self.part = part


class WorkerError(JobError):
    """A worker failed while handling a request."""

    def __init__(self, message, *, reason="worker_error", retryable=False):
        super().__init__(message, reason=reason, retryable=retryable)


@contextmanager
def job_deadline(seconds):
    deadline = time.monotonic() + seconds

    def expire(*_):
        raise JobError("ジョブ全体の期限を超えました", reason="deadline_exceeded", retryable=True)

    def check():
        if time.monotonic() >= deadline:
            expire()

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield check
        check()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def cleanup_actions(*actions):
    primary = sys.exception()
    errors = []
    for action in actions:
        try:
            action()
        except (Exception, KeyboardInterrupt) as exc:
            errors.append(exc)
    if errors:
        if primary is not None:
            with suppress(OSError):
                print("WARNING 後始末の一部に失敗しました", file=sys.stderr, flush=True)
        elif isinstance(errors[0], (JobError, KeyboardInterrupt)):
            raise errors[0]
        else:
            raise JobError("後始末の一部に失敗しました", reason="cleanup_failed") from errors[0]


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
            # 引用の直後は、承認済みの伝達表現が続くときだけ結合する。
            if end.group()[-1] in "」』" and QUOTED_PHRASE.match(line, stop):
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
    if len(parts) > MAX_PARTS:
        errors.append(f"全体が{MAX_PARTS}文を超えています（{len(parts)}文）")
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


def retryable_io(exc):
    return isinstance(exc, (TimeoutError, ConnectionError, EOFError)) or (
        isinstance(exc, OSError) and exc.errno in (errno.EAGAIN, errno.EINTR, errno.EIO, errno.ETIMEDOUT)
    )


def serve_worker(initialize):
    """Serve one JSON response per request, with stdout reserved for the protocol."""
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as replies:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def reply(data):
            print(json.dumps(data, ensure_ascii=False), file=replies, flush=True)

        def reply_error(exc):
            reply({
                "ok": False, "error": type(exc).__name__,
                "reason": exc.reason if isinstance(exc, JobError) else "worker_error",
                "retryable": exc.retryable if isinstance(exc, JobError) else retryable_io(exc),
            })

        try:
            handle = initialize()
        except Exception as exc:
            reply_error(exc)
            return 2
        reply({"ok": True})
        for line in sys.stdin:
            try:
                result = handle(json.loads(line))
                reply({"ok": True, **result})
            except Exception as exc:
                reply_error(exc)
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
            detail = error if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", str(error)) else "WorkerError"
            reason = response.get("reason")
            if not isinstance(reason, str) or not re.fullmatch(r"[a-z_]{1,40}", reason):
                reason = "worker_error"
            raise WorkerError(f"{self.label} の処理エラー（{detail}）", reason=reason,
                              retryable=response.get("retryable") is True)
        return response

    def connection_error(self, exc):
        if isinstance(exc, TimeoutError):
            return WorkerError(f"{self.label} がタイムアウトしました", reason="worker_timeout", retryable=True)
        if isinstance(exc, ValueError):
            return WorkerError(f"{self.label} の応答が不正です", reason="worker_protocol")
        return WorkerError(f"{self.label} との通信に失敗しました", reason="worker_communication",
                           retryable=retryable_io(exc))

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
        except (OSError, EOFError, ValueError, WorkerError) as exc:
            cleanup_actions(lambda: self.close(force=True))
            error = exc if isinstance(exc, WorkerError) else self.connection_error(exc)
            raise WorkerError(f"{self.label} の起動に失敗しました（{error}）",
                              reason=error.reason, retryable=error.retryable) from exc
        except (JobError, KeyboardInterrupt):
            cleanup_actions(lambda: self.close(force=True))
            raise

    def request(self, **request):
        self.start()
        try:
            return self.exchange(request)
        except (OSError, EOFError, ValueError) as exc:
            cleanup_actions(lambda: self.close(force=True))
            raise self.connection_error(exc) from exc
        except (JobError, KeyboardInterrupt) as exc:
            if not isinstance(exc, WorkerError):
                cleanup_actions(lambda: self.close(force=True))
            raise

    def close(self, *, force=False):
        if self.proc is None:
            return
        proc, self.proc = self.proc, None

        def stop():
            try:
                if not force:
                    proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            finally:
                if force or proc.returncode is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5)

        cleanup_actions(proc.stdin.close, stop, proc.stdout.close)


def command_output(command, timeout):
    try:
        return subprocess.run(
            command, check=True, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=timeout,
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise JobError(f"{Path(command[0]).name} がタイムアウトしました（{timeout}秒）",
                       reason="command_timeout", retryable=True) from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise JobError(f"{Path(command[0]).name} の実行に失敗しました。SKILL.md 1節を確認してください",
                       reason="command_failed", retryable=retryable_io(exc)) from exc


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
        cleanup_actions(lambda: temporary.unlink(missing_ok=True))


def write_json(path, data):
    with staged_file(path) as temporary:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)


@contextmanager
def lock_directory(directory, *, output=False):
    if output and directory.is_symlink():
        raise JobError("出力世代フォルダにシンボリックリンクは使用できません", reason="invalid_output")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (directory / ".lock").open("a")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            area, reason = ("出力名", "output_locked") if output else ("作業フォルダ", "work_locked")
            raise JobError(f"同じ{area}で別の処理が実行中です", reason=reason, retryable=True) from exc
        yield
    finally:
        cleanup_actions(lock.close)


def fingerprint(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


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
        return file_sha256(path)
    except (OSError, EOFError, wave.Error):
        return None


def worker_score(response):
    result = response.get("score")
    if (not isinstance(result, dict)
            or type(result.get("reading_length")) is not int or result["reading_length"] < 0
            or type(result.get("duplicate")) is not bool
            or type(result.get("sim")) not in (int, float) or not 0 <= result["sim"] <= 1
            or type(result.get("len_ratio")) not in (int, float)
            or not 0 <= result["len_ratio"] <= sys.float_info.max):
        raise WorkerError("ASR の照合結果が不正です", reason="worker_protocol")
    return result


def candidate_failure(index, candidates):
    errors = [entry for entry in candidates if "error" in entry]
    if errors or len(candidates) != SEED_COUNT or any("score" not in entry for entry in candidates):
        return JobError(f"{index}文目に未評価の候補があります", reason="candidate_incomplete",
                        retryable=any(entry["retryable"] for entry in errors), part=index)
    return JobError(f"{index}文目に照合を通過した候補がありません", 3,
                    reason="sentence_quality_failed", part=index)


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

    def generate_part(self, index, sentence, previous, previous_text, check_deadline):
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
                            raise WorkerError("TTS が完全な WAV を返しませんでした", reason="invalid_candidate_wav")
                        os.replace(temporary, candidate)
                entry["score"] = worker_score(self.asr.request(path=str(candidate), expected=sentence))
            except WorkerError as exc:
                # ワーカーの後始末で別の例外を保持していた場合も期限を確認する。
                check_deadline()
                entry.update(error=exc.reason, retryable=exc.retryable)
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


@contextmanager
def staged_generation(root):
    stage = Path(tempfile.mkdtemp(dir=root, prefix=".pending-"))

    def remove_stage():
        try:
            shutil.rmtree(stage)
        except FileNotFoundError:
            pass

    try:
        yield stage
    finally:
        cleanup_actions(remove_stage)


def verify_audio(path):
    try:
        decoded = command_output(
            ["ffmpeg", "-v", "error", "-xerror", "-err_detect", "explode", "-i", str(path),
             "-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "hash", "-hash", "sha256", "-"],
            FFMPEG_TIMEOUT,
        ).strip()
    except JobError as exc:
        if exc.reason == "command_failed" and not exc.retryable:
            raise JobError("出力音声をデコードできません", reason="invalid_output_audio") from exc
        raise
    if not re.fullmatch(r"SHA256=[0-9a-f]{64}", decoded) or decoded == "SHA256=" + hashlib.sha256(b"").hexdigest():
        raise JobError("出力音声をデコードするとサンプルがありません", reason="invalid_output_audio")


def prepare_audio_pair(wav, generation, *, preview):
    compressed = wav.with_suffix(".m4a")
    command_output(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "aac", "-b:a", "128k", str(compressed)],
        FFMPEG_TIMEOUT,
    )
    files = {}
    for path in (wav, compressed):
        verify_audio(path)
        files[path.suffix[1:]] = {"name": path.name, "sha256": file_sha256(path)}
    write_json(wav.parent / "manifest.json", {
        "schema_version": 1, "generation": generation,
        "mode": "preview" if preview else "generate", "files": files,
    })


def generate_letter(work, voice, parts, out, check_deadline):
    generator = Generator(work, voice)
    meta = {
        "version": 1,
        "parts": [list(part) for part in parts],
        "voice": voice,
        "inputs": generator.inputs,
    }
    meta_path = work / "meta.json"
    if meta_path.exists():
        if read_parts_metadata(meta_path) != meta:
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
            adopted, candidates = generator.generate_part(index, sentence, previous, previous_text, check_deadline)
            log["parts"].append({"part": index, "candidates": candidates})
            if adopted is None:
                raise candidate_failure(index, candidates)
            accepted.append((adopted, gap))
            previous, previous_text = adopted, sentence
        write_json(adopted_file, [wav_digest(path) for path, _ in accepted])
        generator.tts.close()
        join(accepted, work, voice, out)
        result = generator.asr.request(path=str(out), expected="\n".join(s for s, _ in parts))
        log["whole_score"] = worker_score(result)
        if not acceptable(log["whole_score"], whole=True):
            review = work / "review.wav"
            with staged_file(review) as staged_review:
                shutil.copyfile(out, staged_review)
                os.replace(staged_review, review)
            raise JobError("完成音声が全体照合に通りません。作業フォルダの review.wav を確認してください",
                           4, reason="whole_quality_failed")
    finally:
        def save_log():
            log["total_time"] = round(time.monotonic() - start, 1)
            write_json(work / "log.json", log)

        cleanup_actions(generator.tts.close, generator.asr.close, save_log)


def read_metadata_file(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise JobError(f"{path.name} を読み取れません", reason="invalid_metadata") from exc


def read_parts_metadata(path):
    meta = read_metadata_file(path)
    if not isinstance(meta, dict) or type(meta.get("version")) is not int or meta["version"] != 1:
        raise JobError("meta.json の版が無効です", reason="invalid_metadata")
    parts = meta.get("parts")
    if not isinstance(parts, list) or not 1 <= len(parts) <= MAX_PARTS:
        raise JobError("meta.json の parts の形式または文数が無効です", reason="invalid_metadata")
    total = 0
    for index, item in enumerate(parts):
        if (not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str)
                or not 1 <= len(item[0]) <= MAX_SENTENCE or not has_reading(item[0])
                or type(item[1]) not in (int, float)
                or item[1] not in ((0.0,) if index == 0 else (0.4, 0.8))):
            raise JobError("meta.json の文または間隔が無効です", reason="invalid_metadata")
        total += len(item[0])
    if total > MAX_TOTAL:
        raise JobError("meta.json の合計文字数が無効です", reason="invalid_metadata")
    return meta


def rejoin(work, voice, out, parts):
    meta_path = work / "meta.json"
    adopted_file = work / "adopted.json"
    if not meta_path.is_file() or not adopted_file.is_file():
        raise JobError("再連結に使える採用済みパートがありません", reason="invalid_metadata")
    meta = read_parts_metadata(meta_path)
    if parts is not None and [list(part) for part in parts] != meta["parts"]:
        raise JobError("入力文が採用済みパートと一致しません")
    accepted = [
        (work / f"part{index}.wav", gap) for index, (_, gap) in enumerate(meta["parts"], 1)
    ]
    digests = [wav_digest(path) for path, _ in accepted]
    if None in digests or digests != read_metadata_file(adopted_file):
        raise JobError("採用済みパートの WAV に不足または変更があります", reason="invalid_metadata")
    join(accepted, work, voice, out)


def output_base(path):
    return path.parent.resolve() / path.with_suffix(".wav").name


def work_path(args):
    if args.work_dir is not None:
        return args.work_dir.resolve()
    if args.out is not None:
        out = output_base(args.out)
        return out.with_name(out.stem + "-work").resolve()
    return None


def in_output_store(path):
    return any(part.casefold().endswith((VERSION_SUFFIX, PREVIEW_SUFFIX)) for part in path.parts)


def result_json_path(args):
    if args.result_json is None:
        return None
    result = args.result_json.resolve()
    work = work_path(args)
    protected = [path.resolve() for path in (args.text_file, santa_home() / "voice.json") if path is not None]
    for path in (args.out, args.preview_out):
        if path is not None:
            protected.extend(path.with_suffix(suffix).resolve() for suffix in (".wav", ".m4a"))
            protected.append(path.resolve())
    if (result in protected or (work is not None and result.is_relative_to(work))
            or in_output_store(result) or in_output_store(args.result_json.absolute()) or result.is_dir()):
        raise JobError("--result-json には入力・出力・作業フォルダと別のファイルを指定してください",
                       reason="invalid_result_path")
    return result


def build_generation(args, parts, resources, check_deadline):
    if args.out is None or args.out.suffix.lower() != ".wav":
        raise JobError("--out に .wav の出力基準名を指定してください", reason="invalid_output")
    out = output_base(args.out)
    if args.rejoin_only:
        if args.work_dir is None or args.preview_out is None or args.preview_out.suffix.lower() != ".wav":
            raise JobError("--rejoin-only には --work-dir と --preview-out の .wav 指定が必要です",
                           reason="invalid_output")
        if any(getattr(args, name) is not None for name in ("duration_scale", "style_caption", "seed_base")):
            raise JobError("速さ、話し方、seed を変更するときは新しく生成してください", reason="invalid_input")
        target = output_base(args.preview_out)
        if target.stem.casefold() == out.stem.casefold():
            raise JobError("--preview-out は --out と異なる名前にしてください", reason="invalid_output")
    else:
        if args.preview_out is not None:
            raise JobError("--preview-out は --rejoin-only と一緒に指定してください", reason="invalid_output")
        target = out
    work = work_path(args)
    if any(in_output_store(path) for path in (out, target, work)) or any(
        path.is_relative_to(work) for path in (out, target)
    ):
        raise JobError("出力基準名と作業フォルダは、互いに独立した出力世代フォルダ外に指定してください",
                       reason="invalid_output")
    suffix = PREVIEW_SUFFIX if args.rejoin_only else VERSION_SUFFIX
    root = target.with_name(target.stem + suffix)
    voice = read_voice(args)
    check_ffmpeg()
    resources.enter_context(lock_directory(root, output=True))
    resources.enter_context(lock_directory(work))
    stage = resources.enter_context(staged_generation(root))
    staged_wav = stage / target.name
    generation = uuid.uuid4().hex
    if args.rejoin_only:
        rejoin(work, voice, staged_wav, parts)
    else:
        generate_letter(work, voice, parts, staged_wav, check_deadline)
    prepare_audio_pair(staged_wav, generation, preview=args.rejoin_only)
    return stage, root / generation


def timeout_seconds(value):
    seconds = float(value)
    if not 0 < seconds <= sys.float_info.max:
        raise argparse.ArgumentTypeError("期限は正の有限秒数にしてください")
    return seconds


def main(argv=None):
    parser = argparse.ArgumentParser(description="サンタの声を生成する")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="読み上げる文章")
    source.add_argument("--text-file", type=Path, help="読み上げる文章の UTF-8 ファイル")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="入力の事前確認を JSON で返す")
    mode.add_argument("--rejoin-only", action="store_true", help="採用済みパートで聞き比べ用の音声を作る")
    mode.add_argument("--tts-worker", nargs=2, metavar=("MODEL", "CODEC"), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help="通常出力の .wav 基準名")
    parser.add_argument("--preview-out", type=Path, help="--rejoin-only 用の別名の .wav 出力基準名")
    parser.add_argument("--work-dir", type=Path, help="作業フォルダ（既定は出力名に -work を付けたフォルダ）")
    parser.add_argument("--result-json", type=Path, help="終了理由を本文・パスなしの JSON に記録")
    parser.add_argument("--timeout-seconds", type=timeout_seconds, default=JOB_TIMEOUT,
                        help="ジョブ全体の期限（秒、既定は4500）")
    parser.add_argument("--pitch", type=float, help="ピッチ倍率")
    parser.add_argument("--formant", choices=("shifted", "preserved"), help="ピッチ補正時のフォルマント")
    parser.add_argument("--duration-scale", type=float, help="発話時間の倍率")
    parser.add_argument("--style-caption", help="話し方の指定")
    parser.add_argument("--seed-base", type=int, help="最初の候補の seed")
    args = parser.parse_args(argv)

    if args.tts_worker:
        return tts_worker(*args.tts_worker)

    report = error = result_path = generation = None
    mode = "check" if args.check else ("preview" if args.rejoin_only else "generate")
    try:
        with ExitStack() as resources:
            with job_deadline(args.timeout_seconds) as check_deadline:
                result_path = result_json_path(args)
                if result_path is not None:
                    result_path.parent.mkdir(parents=True, exist_ok=True)
                parts = None
                if args.text is not None or args.text_file is not None:
                    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8-sig")
                    parts, report = check_text(text)
                    if report["errors"]:
                        raise JobError("。".join(report["errors"]), reason="invalid_input")
                elif not args.rejoin_only:
                    raise JobError("--text または --text-file が必要です", reason="invalid_input")
                if not args.check:
                    stage, destination = build_generation(args, parts, resources, check_deadline)
            if not args.check:
                os.rename(stage, destination)
                generation = destination.name
    except JobError as exc:
        error = exc
    except (OSError, ValueError, OverflowError, RuntimeError) as exc:
        error = JobError(f"入力またはローカルファイルを処理できません（{type(exc).__name__}）",
                         reason="local_error", retryable=retryable_io(exc))
    except KeyboardInterrupt:
        error = JobError("処理が中断されました", reason="interrupted", retryable=True)

    if result_path is not None:
        result = {"schema_version": 1, "mode": mode, "exit_code": error.code if error else 0,
                  "reason": error.reason if error else "ok", "retryable": error.retryable if error else False}
        if error is not None and error.part is not None:
            result["part"] = error.part
        if generation is not None:
            result["generation"] = generation
        try:
            write_json(result_path, result)
        except (OSError, JobError, KeyboardInterrupt):
            if error is None:
                error = JobError("結果 JSON を保存できません", reason="result_write_failed")
            else:
                with suppress(OSError):
                    print("WARNING 結果 JSON を保存できません", file=sys.stderr, flush=True)
    if args.check:
        report = report or {"sentences": [], "total": 0, "errors": []}
        if error is not None and not report["errors"]:
            report["errors"].append(str(error))
        print(json.dumps(report, ensure_ascii=False))
    elif error is not None:
        print(f"ERROR {error.code} {error}", file=sys.stderr, flush=True)
    else:
        print(f"{'PREVIEW' if args.rejoin_only else 'DONE'} {generation}", flush=True)
    return error.code if error else 0


def stop_on_term(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_on_term)
    sys.exit(main())
