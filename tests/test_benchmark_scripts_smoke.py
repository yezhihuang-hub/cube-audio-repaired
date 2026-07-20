from __future__ import annotations

import json
import math
import copy
import shutil
import struct
import sys
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

import run_aishell_benchmark
import run_diarization_benchmark
import run_sv_benchmark
import prepare_alimeeting_eval


MODEL_SHA256 = "a" * 64
SERVICE_VERSION = "benchmark-test-service-v1"
PREPROCESSING_DESCRIPTION = "test fixture: 16 kHz mono PCM16"


def provenance_args() -> list[str]:
    return [
        "--model-sha256",
        MODEL_SHA256,
        "--service-version",
        SERVICE_VERSION,
        "--preprocessing-description",
        PREPROCESSING_DESCRIPTION,
    ]


def write_wav(path: Path, seconds: float = 0.2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 16_000
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        samples = [
            int(0.1 * 32767 * math.sin(2 * math.pi * 220 * index / sample_rate))
            for index in range(int(sample_rate * seconds))
        ]
        handle.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))


class FakeAPIHandler(BaseHTTPRequestHandler):
    response_by_filename: dict[str, tuple[int, dict]] = {}
    request_counts: dict[str, int] = {}

    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        marker = b'filename="'
        begin = body.find(marker)
        end = body.find(b'"', begin + len(marker))
        filename = body[begin + len(marker) : end].decode("utf-8")
        type(self).request_counts[filename] = type(self).request_counts.get(filename, 0) + 1
        status, payload = self.response_by_filename.get(
            filename,
            (500, {"code": 500, "message": f"no fake response for {filename}"}),
        )
        payload = copy.deepcopy(payload)
        data = payload.get("data") if isinstance(payload, dict) else None
        if (
            200 <= status < 300
            and isinstance(data, dict)
            and isinstance(data.get("embedding"), list)
        ):
            metadata = data.setdefault("model_metadata", {})
            metadata.setdefault("speaker_embedding_model_sha256", MODEL_SHA256)
            metadata.setdefault("speaker_embedding_model_file", "fixture.onnx")
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args) -> None:
        return


class FakeServer:
    def __init__(self, responses: dict[str, tuple[int, dict]]):
        handler = type(
            "ConfiguredFakeAPIHandler",
            (FakeAPIHandler,),
            {"response_by_filename": dict(responses), "request_counts": {}},
        )
        self.handler = handler
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def set_response(self, filename: str, response: tuple[int, dict]) -> None:
        self.handler.response_by_filename[filename] = response

    def request_count(self, filename: str) -> int:
        return self.handler.request_counts.get(filename, 0)


class BenchmarkScriptSmokeTests(unittest.TestCase):
    def test_prepare_alimeeting_uses_complete_wav_stem_and_retains_overlap(self) -> None:
        import numpy as np
        import soundfile as sf

        with tempfile.TemporaryDirectory() as temporary:
            far_root = Path(temporary) / "Eval_Ali_far"
            audio_dir = far_root / "audio_dir"
            textgrid_dir = far_root / "textgrid_dir"
            output = Path(temporary) / "reference-rttm"
            audio_dir.mkdir(parents=True)
            textgrid_dir.mkdir(parents=True)
            audio = audio_dir / "R8001_M8004_MS801.wav"
            sf.write(
                str(audio),
                np.zeros((32_000, 8), dtype=np.float32),
                16_000,
                format="WAVEX",
                subtype="PCM_16",
            )
            (textgrid_dir / "R8001_M8004.TextGrid").write_text(
                '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 2
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "N_SPK8013"
        xmin = 0
        xmax = 2
        intervals: size = 1
        intervals [1]:
            xmin = 1.234
            xmax = 1.996
            text = "later"
    item [2]:
        class = "IntervalTier"
        name = "N_SPK8014"
        xmin = 0
        xmax = 2
        intervals: size = 1
        intervals [1]:
            xmin = 1.000
            xmax = 1.500
            text = "overlap"
''',
                encoding="utf-8",
            )

            manifest = prepare_alimeeting_eval.prepare(
                far_root, output, expected_recordings=1
            )
            rttm = (output / "R8001_M8004_MS801.rttm").read_text(
                encoding="utf-8"
            )
            self.assertEqual(
                rttm.splitlines(),
                [
                    "SPEAKER R8001_M8004_MS801 1 1.00 0.50 <NA> <NA> 2 <NA> <NA>",
                    "SPEAKER R8001_M8004_MS801 1 1.23 0.77 <NA> <NA> 1 <NA> <NA>",
                ],
            )
            self.assertEqual(manifest["recordings"], 1)
            self.assertEqual(manifest["meetings"][0]["channels"], 8)

    def test_aishell_outputs_and_failed_request_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "aishell"
            output = Path(temporary) / "out"
            transcript = root / "transcript" / "aishell_transcript_v0.8.txt"
            transcript.parent.mkdir(parents=True)
            transcript.write_text(
                "BAC009S0001W0001 你好\nBAC009S0001W0002 世界\n",
                encoding="utf-8",
            )
            wav_root = root / "wav" / "test" / "S0001"
            first = wav_root / "BAC009S0001W0001.wav"
            second = wav_root / "BAC009S0001W0002.wav"
            write_wav(first)
            write_wav(second)
            responses = {
                first.name: (200, {"code": 200, "data": [{"text": "你好", "segments": []}]}),
                second.name: (200, {"code": 50060, "message": "synthetic failure"}),
            }
            with FakeServer(responses) as base_url, mock.patch.object(
                sys,
                "argv",
                [
                    "run_aishell_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--output-dir",
                    str(output),
                    "--url",
                    base_url + "/avs/audio/v1/recognition",
                    "--workers",
                    "2",
                    "--expected-count",
                    "0",
                    *provenance_args(),
                ],
            ):
                self.assertEqual(run_aishell_benchmark.main(), 0)
            summary = json.loads((output / "asr_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["selected_utterances"], 2)
            self.assertEqual(summary["failures"], 1)
            self.assertEqual(summary["D"], 2)
            self.assertAlmostEqual(summary["cer"], 0.5)
            self.assertTrue((output / "asr_records.jsonl").is_file())
            self.assertTrue((output / "asr_records.csv").is_file())
            self.assertTrue((output / "asr_run_manifest.json").is_file())
            self.assertEqual(summary["model_sha256"], MODEL_SHA256)

    def test_sv_outputs_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "sv"
            output = Path(temporary) / "out"
            names = ["a1.wav", "a2.wav", "b1.wav", "b2.wav"]
            for name in names:
                write_wav(root / name)
            trials = root / "trials.txt"
            trials.write_text(
                "1 a1.wav a2.wav\n1 b1.wav b2.wav\n"
                "0 a1.wav b1.wav\n0 a2.wav b2.wav\n",
                encoding="utf-8",
            )
            responses = {
                "a1.wav": (200, {"code": 200, "data": {"embedding": [1, 0]}}),
                "a2.wav": (200, {"code": 200, "data": {"embedding": [1, 0]}}),
                "b1.wav": (200, {"code": 200, "data": {"embedding": [0, 1]}}),
                "b2.wav": (200, {"code": 200, "data": {"embedding": [0, 1]}}),
            }
            with FakeServer(responses) as base_url, mock.patch.object(
                sys,
                "argv",
                [
                    "run_sv_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--trials",
                    str(trials),
                    "--output-dir",
                    str(output),
                    "--url",
                    base_url + "/avs/audio/v1/speaker/embedding",
                    "--workers",
                    "2",
                    *provenance_args(),
                ],
            ):
                self.assertEqual(run_sv_benchmark.main(), 0)
            summary = json.loads((output / "sv_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["selected_trials"], 4)
            self.assertEqual(summary["trial_failures"], 0)
            self.assertEqual(summary["eer"], 0.0)
            self.assertEqual(summary["min_dcf_normalized"], 0.0)
            self.assertEqual(summary["dcf_raw"], summary["min_dcf"])
            self.assertEqual(summary["official_min_dcf"], summary["min_dcf_normalized"])
            self.assertIn("official", summary["metric_comparability"])
            self.assertTrue((output / "sv_trial_scores.jsonl").is_file())
            self.assertTrue((output / "sv_trial_scores.csv").is_file())
            self.assertTrue((output / "sv_run_manifest.json").is_file())
            self.assertTrue((output / "sv_embedding_cache_manifest.json").is_file())
            embedding_records = [
                json.loads(line)
                for line in (output / "sv_embeddings.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(
                {record["reported_model_sha256"] for record in embedding_records},
                {MODEL_SHA256},
            )

    def test_sv_refuses_service_model_sha_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "sv"
            output = Path(temporary) / "out"
            for name in ("a.wav", "b.wav"):
                write_wav(root / name)
            trials = root / "trials.txt"
            trials.write_text("1 a.wav b.wav\n", encoding="utf-8")
            wrong_metadata = {
                "speaker_embedding_model_sha256": "b" * 64,
                "speaker_embedding_model_file": "wrong.onnx",
            }
            responses = {
                name: (
                    200,
                    {
                        "code": 200,
                        "data": {
                            "embedding": [1, 0],
                            "model_metadata": wrong_metadata,
                        },
                    },
                )
                for name in ("a.wav", "b.wav")
            }
            with FakeServer(responses) as base_url, mock.patch.object(
                sys,
                "argv",
                [
                    "run_sv_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--trials",
                    str(trials),
                    "--output-dir",
                    str(output),
                    "--url",
                    base_url + "/avs/audio/v1/speaker/embedding",
                    *provenance_args(),
                ],
            ):
                with self.assertRaisesRegex(
                    SystemExit, "identity verification failed"
                ):
                    run_sv_benchmark.main()

    def test_aishell_full_run_rejects_incomplete_split_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "aishell"
            output = Path(temporary) / "out"
            transcript = root / "transcript" / "aishell_transcript_v0.8.txt"
            transcript.parent.mkdir(parents=True)
            transcript.write_text("BAC009S0001W0001 测试\n", encoding="utf-8")
            write_wav(root / "wav" / "test" / "S0001" / "BAC009S0001W0001.wav")
            with mock.patch.object(
                sys,
                "argv",
                [
                    "run_aishell_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--output-dir",
                    str(output),
                    *provenance_args(),
                ],
            ):
                with self.assertRaisesRegex(SystemExit, "expected 7176"):
                    run_aishell_benchmark.main()

    def test_aishell_resume_retries_failed_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "aishell"
            output = Path(temporary) / "out"
            transcript = root / "transcript" / "aishell_transcript_v0.8.txt"
            transcript.parent.mkdir(parents=True)
            utterance_id = "BAC009S0001W0001"
            transcript.write_text(f"{utterance_id} 测试\n", encoding="utf-8")
            audio = root / "wav" / "test" / "S0001" / f"{utterance_id}.wav"
            write_wav(audio)
            server = FakeServer({audio.name: (200, {"code": 50060, "message": "retry me"})})
            with server as base_url:
                base_argv = [
                    "run_aishell_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--output-dir",
                    str(output),
                    "--url",
                    base_url + "/avs/audio/v1/recognition",
                    "--expected-count",
                    "1",
                    *provenance_args(),
                ]
                with mock.patch.object(sys, "argv", base_argv):
                    self.assertEqual(run_aishell_benchmark.main(), 0)
                self.assertEqual(server.request_count(audio.name), 1)
                first_summary = json.loads((output / "asr_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(first_summary["failures"], 1)

                server.set_response(
                    audio.name,
                    (200, {"code": 200, "data": [{"text": "测试", "segments": []}]}),
                )
                with mock.patch.object(sys, "argv", [*base_argv, "--resume"]):
                    self.assertEqual(run_aishell_benchmark.main(), 0)
                self.assertEqual(server.request_count(audio.name), 2)
                resumed_summary = json.loads((output / "asr_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(resumed_summary["failures"], 0)
                self.assertEqual(resumed_summary["cer"], 0.0)

                mismatched_argv = [*base_argv, "--resume"]
                version_index = mismatched_argv.index("--service-version") + 1
                mismatched_argv[version_index] = "benchmark-test-service-v2"
                with mock.patch.object(sys, "argv", mismatched_argv):
                    with self.assertRaisesRegex(SystemExit, "fingerprint mismatch"):
                        run_aishell_benchmark.main()
                self.assertEqual(server.request_count(audio.name), 2)

    def test_sv_resume_retries_only_failed_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "sv"
            output = Path(temporary) / "out"
            names = ["a1.wav", "a2.wav", "b1.wav", "b2.wav"]
            for name in names:
                write_wav(root / name)
            trials = root / "trials.txt"
            trials.write_text(
                "a1.wav a2.wav target\nb1.wav b2.wav target\n"
                "a1.wav b1.wav nontarget\na2.wav b2.wav nontarget\n",
                encoding="utf-8",
            )
            responses = {
                "a1.wav": (200, {"code": 200, "data": {"embedding": [1, 0]}}),
                "a2.wav": (200, {"code": 50060, "message": "retry me"}),
                "b1.wav": (200, {"code": 200, "data": {"embedding": [0, 1]}}),
                "b2.wav": (200, {"code": 200, "data": {"embedding": [0, 1]}}),
            }
            server = FakeServer(responses)
            with server as base_url:
                base_argv = [
                    "run_sv_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--trials",
                    str(trials),
                    "--output-dir",
                    str(output),
                    "--url",
                    base_url + "/avs/audio/v1/speaker/embedding",
                    *provenance_args(),
                ]
                with mock.patch.object(sys, "argv", base_argv):
                    self.assertEqual(run_sv_benchmark.main(), 0)
                self.assertEqual(server.request_count("a2.wav"), 1)
                server.set_response(
                    "a2.wav",
                    (200, {"code": 200, "data": {"embedding": [1, 0]}}),
                )
                with mock.patch.object(sys, "argv", [*base_argv, "--resume"]):
                    self.assertEqual(run_sv_benchmark.main(), 0)
                self.assertEqual(server.request_count("a2.wav"), 2)
                for name in ("a1.wav", "b1.wav", "b2.wav"):
                    self.assertEqual(server.request_count(name), 1)
                summary = json.loads((output / "sv_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["embedding_failures"], 0)
                self.assertEqual(summary["trial_failures"], 0)

    def test_sv_trial_orders_and_extensionless_audio_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = root / "test" / "speaker"
            audio = nested / "utterance.wav"
            write_wav(audio)
            trials = root / "trials.txt"
            trials.write_text(
                "target utterance other\n"
                "utterance other nontarget\n"
                "1 utterance other\n"
                "utterance other 0\n",
                encoding="utf-8",
            )
            parsed = list(run_sv_benchmark.iter_trials(trials))
            self.assertEqual([trial.label for trial in parsed], [True, False, True, False])
            self.assertEqual(run_sv_benchmark.AudioResolver(root).resolve("utterance"), audio.resolve())

    def test_sv_embedding_cache_is_safely_reusable_across_trial_protocols(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "sv"
            first_output = Path(temporary) / "dialect-out"
            second_output = Path(temporary) / "device-out"
            names = ["a1.wav", "a2.wav", "b1.wav", "b2.wav"]
            for name in names:
                write_wav(root / name)
            dialect_trials = root / "trials_cross_dialect"
            dialect_trials.write_text(
                "a1.wav a2.wav target\nb1.wav b2.wav target\n"
                "a1.wav b1.wav nontarget\na2.wav b2.wav nontarget\n",
                encoding="utf-8",
            )
            device_trials = root / "trials_cross_device"
            device_trials.write_text(
                "a1.wav a2.wav target\na1.wav b1.wav nontarget\n",
                encoding="utf-8",
            )
            responses = {
                "a1.wav": (200, {"code": 200, "data": {"embedding": [1, 0]}}),
                "a2.wav": (200, {"code": 200, "data": {"embedding": [1, 0]}}),
                "b1.wav": (200, {"code": 200, "data": {"embedding": [0, 1]}}),
                "b2.wav": (200, {"code": 200, "data": {"embedding": [0, 1]}}),
            }
            server = FakeServer(responses)
            with server as base_url:
                first_argv = [
                    "run_sv_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--trials",
                    str(dialect_trials),
                    "--output-dir",
                    str(first_output),
                    "--url",
                    base_url + "/avs/audio/v1/speaker/embedding",
                    *provenance_args(),
                ]
                with mock.patch.object(sys, "argv", first_argv):
                    self.assertEqual(run_sv_benchmark.main(), 0)
                counts_after_first = {
                    name: server.request_count(name) for name in names
                }

                second_output.mkdir(parents=True)
                for filename in (
                    "sv_embeddings.jsonl",
                    "sv_embedding_cache_manifest.json",
                ):
                    shutil.copy2(first_output / filename, second_output / filename)
                second_argv = [
                    "run_sv_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--trials",
                    str(device_trials),
                    "--output-dir",
                    str(second_output),
                    "--url",
                    base_url + "/avs/audio/v1/speaker/embedding",
                    "--resume",
                    *provenance_args(),
                ]
                with mock.patch.object(sys, "argv", second_argv):
                    self.assertEqual(run_sv_benchmark.main(), 0)
                self.assertEqual(
                    {name: server.request_count(name) for name in names},
                    counts_after_first,
                )
                summary = json.loads((second_output / "sv_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["selected_trials"], 2)
                self.assertEqual(summary["unique_audio"], 3)
                first_manifest = json.loads(
                    (first_output / "sv_run_manifest.json").read_text(encoding="utf-8")
                )
                second_manifest = json.loads(
                    (second_output / "sv_run_manifest.json").read_text(encoding="utf-8")
                )
                self.assertNotEqual(
                    first_manifest["fingerprint"]["trials_sha256"],
                    second_manifest["fingerprint"]["trials_sha256"],
                )
                first_cache_manifest = json.loads(
                    (first_output / "sv_embedding_cache_manifest.json").read_text(encoding="utf-8")
                )
                second_cache_manifest = json.loads(
                    (second_output / "sv_embedding_cache_manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(
                    first_cache_manifest["fingerprint_sha256"],
                    second_cache_manifest["fingerprint_sha256"],
                )
                self.assertNotIn("trials_sha256", first_cache_manifest["fingerprint"])
                self.assertNotIn("endpoint", first_cache_manifest["fingerprint"])

    def test_diarization_rttm_outputs_and_perfect_score(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "alimeeting"
            output = Path(temporary) / "out"
            audio = root / "Eval_Ali_far" / "meeting.wav"
            write_wav(audio, seconds=2.0)
            reference = root / "reference.rttm"
            reference.write_text(
                "SPEAKER meeting 1 0.000 1.000 <NA> <NA> alice <NA> <NA>\n"
                "SPEAKER meeting 1 1.000 1.000 <NA> <NA> bob <NA> <NA>\n",
                encoding="utf-8",
            )
            responses = {
                "meeting.wav": (
                    200,
                    {
                        "code": 200,
                        "data": [
                            {
                                "text": "",
                                "segments": [
                                    {"start": 0, "end": 1000, "spk": "x"},
                                    {"start": 1000, "end": 2000, "spk": "y"},
                                ],
                            }
                        ],
                    },
                )
            }
            with FakeServer(responses) as base_url, mock.patch.object(
                sys,
                "argv",
                [
                    "run_diarization_benchmark.py",
                    "--dataset-root",
                    str(root),
                    "--reference-rttm",
                    str(reference),
                    "--output-dir",
                    str(output),
                    "--url",
                    base_url + "/avs/audio/v1/recognition",
                    "--collar",
                    "0",
                ],
            ):
                self.assertEqual(run_diarization_benchmark.main(), 0)
            summary = json.loads((output / "diarization_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["failures"], 0)
            self.assertEqual(summary["der"], 0.0)
            self.assertEqual(summary["jer_macro"], 0.0)
            self.assertTrue((output / "system.rttm").is_file())
            self.assertTrue((output / "diarization_per_meeting.csv").is_file())

    def test_diarization_extracts_channel_one_from_wavex(self) -> None:
        import numpy as np
        import soundfile as sf

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "official-style-8ch.wav"
            destination = root / "channel-one.wav"
            frames = np.zeros((1600, 8), dtype=np.float32)
            frames[:, 0] = 0.125
            frames[:, 1] = -0.25
            sf.write(
                str(source),
                frames,
                16_000,
                format="WAVEX",
                subtype="PCM_16",
            )

            # Python 3.11's wave module rejects this official AliMeeting-style
            # WAVE_FORMAT_EXTENSIBLE container, so this exercises the fallback.
            with self.assertRaises(wave.Error):
                with wave.open(str(source), "rb"):
                    pass

            result = run_diarization_benchmark.extract_first_channel(
                source, destination
            )
            self.assertEqual(result, destination)
            data, sample_rate = sf.read(str(destination), always_2d=True)
            self.assertEqual(sample_rate, 16_000)
            self.assertEqual(data.shape, (1600, 1))
            self.assertTrue(np.allclose(data[:, 0], frames[:, 0], atol=1 / 32768))


if __name__ == "__main__":
    unittest.main()
