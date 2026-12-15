import contextlib
import io
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import santa_generate as santa


PASS_SCORE = {"sim": 1.0, "len_ratio": 1.0, "duplicate": False, "reading_length": 5}
FAIL_SCORE = {**PASS_SCORE, "sim": 0.25}


def write_tone(path):
    samples = [int(8000 * math.sin(2 * math.pi * 440 * frame / 48000)) for frame in range(14400)]
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        audio.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def run_cli(args):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = santa.main(args)
    return code, stdout.getvalue(), stderr.getvalue()


class TextTests(unittest.TestCase):
    def test_quotes_and_paragraphs(self):
        text = "「やあ！」とても元気。『うれしい！』もっと遊ぼう。\n\n「またね？」と言った。"
        self.assertEqual(santa.split_sentences(text), [
            ("「やあ！」", 0.0), ("とても元気。", 0.4), ("『うれしい！』", 0.4),
            ("もっと遊ぼう。", 0.4), ("「またね？」と言った。", 0.8),
        ])

    def test_punctuation_and_line_breaks(self):
        self.assertEqual(santa.split_sentences("やあ、元気！？次だよ…\nまたね．おしまい"), [
            ("やあ、元気！？", 0.0), ("次だよ…", 0.4), ("またね．", 0.4), ("おしまい", 0.4),
        ])

    def test_counts_after_laugh_normalization(self):
        parts, report = santa.check_text("  ホッホッホー！\n\n  こんにちは。  ")
        self.assertEqual(parts, [("ホウホウホウ！", 0.0), ("こんにちは。", 0.8)])
        self.assertEqual(report["total"], 13)
        self.assertEqual(report["errors"], [])

    def test_limits_in_both_modes(self):
        self.assertEqual(santa.check_text("あ。" * 20)[1]["errors"], [])
        self.assertEqual(santa.check_text("\n".join(["あ" * 40] * 5))[1]["errors"], [])
        self.assertIn("40文字", santa.check_text("あ" * 41)[1]["errors"][0])
        self.assertIn("200文字", santa.check_text("\n".join(["あ" * 40] * 5 + ["あ"]))[1]["errors"][0])
        long_input = ["--text", "あ。" * 21]
        with patch.object(santa, "check_ffmpeg") as ffmpeg:
            self.assertEqual(run_cli(["--check", *long_input])[0], 2)
            code, _, stderr = run_cli(long_input)
        self.assertEqual(code, 2)
        self.assertIn("20文", stderr)
        ffmpeg.assert_not_called()


class ScoreTests(unittest.TestCase):
    def test_readings_short_exact_duplicate_and_whole_threshold(self):
        kana = {"元気": "ゲンキ", "げんき": "ゲンキ", "はい": "ハイ", "うん": "ウン"}
        converter = Mock()
        converter.convert.side_effect = lambda text: [{"kana": kana.get(text.rstrip("。!"), text)}]
        with patch.object(santa, "reading_converter", return_value=converter):
            self.assertTrue(santa.acceptable(santa.score("元気。", "げんき！")))
            self.assertFalse(santa.acceptable(santa.score("はい", "うん")))
            repeated = santa.score("ホウホウホウ！", "ホーホーホーホーホーホー")
            self.assertTrue(repeated["duplicate"])
            self.assertFalse(santa.acceptable(repeated))
        borderline = {**PASS_SCORE, "sim": 0.8, "len_ratio": 0.8}
        self.assertTrue(santa.acceptable(borderline))
        self.assertFalse(santa.acceptable(borderline, whole=True))


class JobTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.base = self.root / "letter.wav"
        self.work = self.root / "work"
        self.result = self.root / "result.json"
        self.args = ["--text", "こんにちは。", "--out", str(self.base),
                     "--work-dir", str(self.work), "--result-json", str(self.result)]
        home = patch.object(santa, "santa_home", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)

    def result_data(self):
        return json.loads(self.result.read_text())

    def fake_generator(self, candidates):
        generator = Mock(inputs=[])
        generator.generate_part.return_value = (None, candidates)
        return generator

    def test_exit_reasons_and_result_privacy(self):
        failed = {"score": FAIL_SCORE}
        transient = {"error": "worker_timeout", "retryable": True}
        permanent = {"error": "worker_protocol", "retryable": False}
        cases = [
            ([failed] * 6, 3, "sentence_quality_failed", False),
            ([failed] * 5 + [transient], 2, "candidate_incomplete", True),
            ([permanent] * 6, 2, "candidate_incomplete", False),
            ([failed] * 5 + [permanent], 2, "candidate_incomplete", False),
        ]
        for candidates, expected, reason, retryable in cases:
            with self.subTest(reason=reason, retryable=retryable):
                generator = self.fake_generator(candidates)
                with patch.object(santa, "Generator", return_value=generator), patch.object(santa, "check_ffmpeg"):
                    code, _, _ = run_cli(self.args)
                self.assertEqual(code, expected)
                self.assertEqual(self.result_data(), {
                    "schema_version": 1, "mode": "generate", "exit_code": expected,
                    "reason": reason, "retryable": retryable, "part": 1,
                })

    def test_cleanup_errors_preserve_quality_reason_and_attempt_every_action(self):
        generator = self.fake_generator([{"score": FAIL_SCORE}] * 6)
        generator.tts.close.side_effect = OSError("close failed")
        generator.asr.close.side_effect = OSError("close failed")
        files = []
        write_json = santa.write_json

        def fail_log(path, data):
            files.append(path.name)
            if path.name == "log.json":
                raise OSError("log failed")
            write_json(path, data)

        with (patch.object(santa, "Generator", return_value=generator), patch.object(santa, "check_ffmpeg"),
              patch.object(santa, "write_json", side_effect=fail_log)):
            code, _, stderr = run_cli(self.args)
        self.assertEqual(code, 3)
        self.assertIn("ERROR 3", stderr)
        self.assertEqual(self.result_data()["reason"], "sentence_quality_failed")
        generator.tts.close.assert_called_once()
        generator.asr.close.assert_called_once()
        self.assertIn("log.json", files)

    def test_transport_failure_survives_close_failure(self):
        worker = santa.JsonWorker("ASR", [], 1)
        with (patch.object(worker, "start"), patch.object(worker, "exchange", side_effect=EOFError),
              patch.object(worker, "close", side_effect=OSError), contextlib.redirect_stderr(io.StringIO())):
            with self.assertRaises(santa.WorkerError) as failure:
                worker.request(path="test.wav")
        self.assertEqual(failure.exception.reason, "worker_communication")
        self.assertTrue(failure.exception.retryable)

    def test_worker_timeout_stops_the_child(self):
        child = """\
import sys
import time
print('{"ok": true}', flush=True)
sys.stdin.readline()
time.sleep(30)
"""
        worker = santa.JsonWorker("ASR", [sys.executable, "-c", child], 2)
        self.addCleanup(worker.close, force=True)
        worker.start()
        process = worker.proc
        worker.timeout = 0.1
        with self.assertRaises(santa.WorkerError) as failure:
            worker.request(path="test.wav")
        self.assertEqual(failure.exception.reason, "worker_timeout")
        self.assertTrue(failure.exception.retryable)
        self.assertIsNone(worker.proc)
        self.assertIsNotNone(process.poll())

    def test_global_deadline_interrupts_preflight(self):
        with patch.object(santa, "check_ffmpeg", side_effect=lambda: time.sleep(1)):
            code, _, _ = run_cli([*self.args, "--timeout-seconds", "0.1"])
        self.assertEqual(code, 2)
        self.assertEqual(self.result_data()["reason"], "deadline_exceeded")
        self.assertTrue(self.result_data()["retryable"])

    def test_deadline_during_output_validation_discards_stage(self):
        def validate(wav, _generation, *, preview):
            self.assertFalse(preview)
            wav.write_bytes(b"test")
            time.sleep(1)

        with (patch.object(santa, "check_ffmpeg"), patch.object(santa, "generate_letter"),
              patch.object(santa, "prepare_audio_pair", side_effect=validate) as prepare):
            code, _, _ = run_cli([*self.args, "--timeout-seconds", "0.2"])
        self.assertEqual(code, 2)
        prepare.assert_called_once()
        self.assertEqual(self.result_data()["reason"], "deadline_exceeded")
        self.assertEqual(list((self.root / "letter.versions").iterdir()), [self.root / "letter.versions/.lock"])

    def test_deadline_during_worker_cleanup_prevents_next_candidate(self):
        generator = object.__new__(santa.Generator)
        generator.work, generator.ref = self.work, self.root / "unused.wav"
        generator.inputs, generator.voice = [], santa.DEFAULT_VOICE
        generator.tts, generator.asr = Mock(), Mock()

        def fail_request(**_request):
            try:
                raise santa.WorkerError("timeout", reason="worker_timeout", retryable=True)
            except santa.WorkerError:
                santa.cleanup_actions(lambda: time.sleep(1))
                raise

        generator.tts.request.side_effect = fail_request
        with patch.object(santa, "Generator", return_value=generator), patch.object(santa, "check_ffmpeg"):
            code, _, _ = run_cli([*self.args, "--timeout-seconds", "0.2"])
        self.assertEqual(code, 2)
        self.assertEqual(self.result_data()["reason"], "deadline_exceeded")
        generator.tts.request.assert_called_once()

    def test_check_records_invalid_input_before_output_directory_exists(self):
        result = self.root / "results" / "check.json"
        code, stdout, _ = run_cli(["--check", "--text", "あ。" * 21, "--result-json", str(result)])
        self.assertEqual(code, 2)
        self.assertIn("20文", json.loads(stdout)["errors"][0])
        self.assertEqual(json.loads(result.read_text())["reason"], "invalid_input")

    def test_output_lock_blocks_distinct_work_directories(self):
        with santa.lock_directory(self.root / "letter.versions", output=True), patch.object(santa, "check_ffmpeg"):
            code, _, _ = run_cli(self.args)
        self.assertEqual(code, 2)
        self.assertEqual(self.result_data()["reason"], "output_locked")
        self.assertTrue(self.result_data()["retryable"])
        self.assertFalse(self.work.exists())

    def test_preview_requires_distinct_basename(self):
        args = [*self.args, "--rejoin-only"]
        with patch.object(santa, "check_ffmpeg") as ffmpeg:
            for preview_args in ([], ["--preview-out", str(self.root / "other" / "letter.wav")]):
                code, _, stderr = run_cli([*args, *preview_args])
                self.assertEqual(code, 2)
                self.assertEqual(len(stderr.splitlines()), 1)
                self.assertEqual(self.result_data()["reason"], "invalid_output")
        ffmpeg.assert_not_called()

    def test_invalid_rejoin_metadata_is_one_line_exit_2(self):
        self.work.mkdir()
        (self.work / "adopted.json").write_text("[]")
        args = [*self.args, "--rejoin-only", "--preview-out", str(self.root / "preview.wav")]
        invalid = [
            [], {"version": True, "parts": [["あ", 0.0]]}, {"version": 2, "parts": [["あ", 0.0]]},
            {"version": 1, "parts": "あ"}, {"version": 1, "parts": []},
            {"version": 1, "parts": [["あ", 0.0]] * 21}, {"version": 1, "parts": [["あ"]]},
            {"version": 1, "parts": [[1, 0.0]]}, {"version": 1, "parts": [["あ", False]]},
            {"version": 1, "parts": [["あ", 0.4]]}, {"version": 1, "parts": [["あ", 0.0], ["い", 0]]},
            {"version": 1, "parts": [["あ", 0.0], ["い", float("nan")]]},
        ]
        with patch.object(santa, "check_ffmpeg"):
            for content in [*(json.dumps(meta) for meta in invalid), "{"]:
                with self.subTest(content=content):
                    (self.work / "meta.json").write_text(content)
                    code, _, stderr = run_cli(args)
                    self.assertEqual(code, 2)
                    self.assertEqual(len(stderr.splitlines()), 1)
                    self.assertEqual(self.result_data()["reason"], "invalid_metadata")


@unittest.skipUnless(shutil.which("ffmpeg"), "音声ペアのテストには ffmpeg が必要です")
class AudioTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.work = self.root / "work"
        self.out = self.root / "letter.wav"
        self.result = self.root / "result.json"
        self.args = ["--out", str(self.out), "--work-dir", str(self.work), "--result-json", str(self.result)]
        home = patch.object(santa, "santa_home", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)

    def fake_generator(self):
        generator = object.__new__(santa.Generator)
        generator.work = self.work
        generator.inputs = []
        generator.voice = santa.DEFAULT_VOICE
        generator.ref = self.root / "unused.wav"
        generator.tts, generator.asr = Mock(), Mock()
        generator.tts.request.side_effect = lambda **req: write_tone(req["output"])
        generator.asr.request.return_value = {"score": PASS_SCORE}
        return generator

    def generate(self, generator):
        with patch.object(santa, "Generator", return_value=generator):
            return run_cli([*self.args, "--text", "こんにちは。"])

    def assert_manifest(self, root, mode, stem):
        result = json.loads(self.result.read_text())
        version = root / result["generation"]
        manifest = json.loads((version / "manifest.json").read_text())
        self.assertEqual(manifest["generation"], version.name)
        self.assertEqual(manifest["mode"], mode)
        for extension in ("wav", "m4a"):
            path = version / f"{stem}.{extension}"
            self.assertEqual(manifest["files"][extension], {"name": path.name, "sha256": santa.file_sha256(path)})
        return version

    def test_generations_preview_and_failed_m4a_decode(self):
        normal = self.root / "letter.versions"
        generator = self.fake_generator()
        generator.asr.request.side_effect = [
            santa.WorkerError("timeout", reason="worker_timeout", retryable=True),
            {"score": PASS_SCORE}, {"score": PASS_SCORE},
        ]
        with patch.object(santa, "verify_audio", wraps=santa.verify_audio) as verify:
            code, stdout, stderr = self.generate(generator)
        self.assertEqual(code, 0, stderr)
        self.assertEqual([call.args[0].suffix for call in verify.call_args_list], [".wav", ".m4a"])
        first = self.assert_manifest(normal, "generate", "letter")
        self.assertEqual(stdout.strip(), f"DONE {first.name}")
        original = {path.name: path.read_bytes() for path in first.iterdir()}

        code, _, stderr = self.generate(self.fake_generator())
        self.assertEqual(code, 0, stderr)
        second = self.assert_manifest(normal, "generate", "letter")
        self.assertNotEqual(first, second)

        preview = self.root / "comparison.wav"
        code, stdout, stderr = run_cli([*self.args, "--rejoin-only", "--preview-out", str(preview)])
        self.assertEqual(code, 0, stderr)
        preview_version = self.assert_manifest(self.root / "comparison.previews", "preview", "comparison")
        self.assertEqual(stdout.strip(), f"PREVIEW {preview_version.name}")
        self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()}, original)

        command_output = santa.command_output

        def corrupt_compressed(command, timeout):
            result = command_output(command, timeout)
            if "aac" in command:
                Path(command[-1]).write_bytes(b"broken m4a")
            return result

        with patch.object(santa, "command_output", side_effect=corrupt_compressed):
            code, _, _ = self.generate(self.fake_generator())
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(self.result.read_text())["reason"], "invalid_output_audio")
        self.assertEqual({path for path in normal.iterdir() if path.is_dir()}, {first, second})
        self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()}, original)

    def test_whole_asr_failure_keeps_review_and_does_not_publish(self):
        generator = self.fake_generator()
        generator.asr.request.side_effect = [{"score": PASS_SCORE}, {"score": FAIL_SCORE}]
        code, _, stderr = self.generate(generator)
        self.assertEqual(code, 4, stderr)
        self.assertEqual(json.loads(self.result.read_text())["reason"], "whole_quality_failed")
        self.assertTrue((self.work / "review.wav").is_file())
        self.assertEqual(list((self.root / "letter.versions").glob("*/manifest.json")), [])


if __name__ == "__main__":
    unittest.main()
