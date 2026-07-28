from __future__ import annotations

import concurrent.futures
import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

try:
    import loguru  # noqa: F401
except ImportError:
    # Correlation itself is deliberately dependency-free.  A no-op logger lets
    # this protocol regression run even before the application wheelhouse has
    # been installed; application import tests still verify the real dependency.
    class _NoOpLogger:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    sys.modules["loguru"] = types.SimpleNamespace(logger=_NoOpLogger())

try:
    from audio.service.asr.sherpa_onnx_worker import (
        ModelWorker,
        WorkerStartupError,
        WorkerTimeoutError,
        _worker_main,
    )

    WORKER_AVAILABLE = True
    WORKER_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - dependency installation stage
    WORKER_AVAILABLE = False
    WORKER_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def fake_worker_main(task_queue, result_queue, config) -> None:
    """Spawn-safe fake that intentionally completes requests out of order."""

    result_queue.put(
        {
            "kind": "ready",
            "ok": True,
            "payload": {"fake": True, "model_prefix": config.get("model_prefix")},
        }
    )
    writers: list[threading.Thread] = []

    def answer(message) -> None:
        payload = dict(message.get("payload") or {})
        time.sleep(float(payload.get("delay_ms", 0)) / 1000)
        result_queue.put(
            {
                "kind": "response",
                "request_id": str(message["request_id"]),
                "ok": True,
                "payload": {
                    "echo": payload.get("value"),
                    "handled_request_id": str(message["request_id"]),
                },
            }
        )

    while True:
        message = task_queue.get()
        if message.get("kind") == "stop":
            break
        if message.get("kind") != "request":
            continue
        writer = threading.Thread(target=answer, args=(dict(message),), daemon=True)
        writers.append(writer)
        writer.start()
    for writer in writers:
        writer.join(timeout=1)


@unittest.skipUnless(WORKER_AVAILABLE, f"worker dependencies unavailable: {WORKER_IMPORT_ERROR}")
class CorrelatedWorkerProtocolTests(unittest.TestCase):
    def make_worker(self) -> "ModelWorker":
        return ModelWorker(
            model_prefix="unused-by-fake",
            worker_target=fake_worker_main,
            default_timeout=5,
            start_method="spawn",
        )

    def test_ready_handshake_and_health_like_echo(self) -> None:
        worker = self.make_worker()
        try:
            ready = worker.start(timeout=5)
            self.assertTrue(ready["fake"])
            self.assertTrue(worker.is_ready())
            self.assertTrue(worker.is_running())
            result = worker.submit("echo", {"value": "ready"})
            self.assertEqual(result["echo"], "ready")
        finally:
            worker.stop(reason="test complete", force=True)

    def test_recognition_payload_forwards_aios_language_and_hotwords(self) -> None:
        worker = self.make_worker()
        expected = {"text": "识别完成"}
        with patch.object(worker, "submit", return_value=expected) as submit:
            result = worker.recognize(
                "meeting.wav",
                "AIOS,摩尔线程",
                key="meeting-request",
                language="en-US",
                diarize=True,
                num_speakers=2,
                allow_partial=False,
                timeout=90,
            )

        self.assertIs(result, expected)
        submit.assert_called_once_with(
            "recognize",
            {
                "wav_path": "meeting.wav",
                "hotwords": "AIOS,摩尔线程",
                "key": "meeting-request",
                "language": "en-US",
                "diarize": True,
                "num_speakers": 2,
                "allow_partial": False,
            },
            timeout=90,
        )

    def test_pre_start_gate_failure_never_creates_worker_process(self) -> None:
        checks: list[str] = []

        def reject() -> None:
            checks.append("called")
            raise RuntimeError("strict manifest rejected")

        worker = ModelWorker(
            model_prefix="unused-by-fake",
            worker_target=fake_worker_main,
            pre_start_check=reject,
            default_timeout=5,
            start_method="spawn",
        )
        with self.assertRaises(WorkerStartupError) as raised:
            worker.start(timeout=5)
        self.assertIn("strict manifest rejected", str(raised.exception))
        self.assertEqual(checks, ["called"])
        self.assertFalse(worker.is_running())
        self.assertIsNone(worker._process)
        self.assertIsNone(worker._task_queue)
        self.assertIsNone(worker._result_queue)

    def test_keyboard_interrupt_while_waiting_for_task_is_clean_shutdown(self) -> None:
        class InterruptingQueue:
            def get(self):
                raise KeyboardInterrupt

        class RecordingQueue:
            def __init__(self):
                self.messages = []

            def put(self, message):
                self.messages.append(message)

        class FakeRuntime:
            def __init__(self, config):
                self.config = config

            def capabilities(self):
                return {"fake": True}

        results = RecordingQueue()
        with patch(
            "audio.service.asr.sherpa_onnx_worker._SherpaRuntime", FakeRuntime
        ):
            _worker_main(InterruptingQueue(), results, {})

        self.assertEqual(len(results.messages), 1)
        self.assertEqual(results.messages[0]["kind"], "ready")
        self.assertTrue(results.messages[0]["ok"])

    def test_out_of_order_results_never_cross_concurrent_callers(self) -> None:
        worker = self.make_worker()
        try:
            values = list(range(24))
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                futures = {
                    value: executor.submit(
                        worker.submit,
                        "echo",
                        {"value": value, "delay_ms": (24 - value) * 3},
                    )
                    for value in values
                }
                observed = {value: future.result(timeout=10)["echo"] for value, future in futures.items()}
            self.assertEqual(observed, {value: value for value in values})
            self.assertEqual(len(set(observed.values())), len(values))
        finally:
            worker.stop(reason="test complete", force=True)

    def test_timeout_recycles_channel_so_late_result_cannot_pollute_next_call(self) -> None:
        worker = self.make_worker()
        try:
            with self.assertRaises(WorkerTimeoutError):
                worker.submit("echo", {"value": "late", "delay_ms": 300}, timeout=0.03)
            result = worker.submit("echo", {"value": "fresh", "delay_ms": 0}, timeout=5)
            self.assertEqual(result["echo"], "fresh")
        finally:
            worker.stop(reason="test complete", force=True)


if __name__ == "__main__":
    unittest.main()
