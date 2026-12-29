"""Unit tests for Phase 08 storage, multi-metric eval, collation, CUDA guards, and OIDC/rate limit."""

from __future__ import annotations

import http.server
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from shift.core.contracts import QAItem, check_structured_answer
from shift.inference import (
    ProviderError,
    UnsupportedTrainingError,
    VLLMMultiLoRAProvider,
    evaluate_closed_book,
    resolve_torch_device_and_dtype,
)
from shift.security import (
    OIDCConfig,
    RateLimitExceeded,
    SlidingWindowRateLimiter,
    mint_hs256_jwt,
    verify_oidc_jwt,
)
from shift.storage import ArtifactStorageError, LocalArtifactStore, S3ArtifactStore
from shift.training import collate_encoded_batch


class _FakeS3Handler(http.server.BaseHTTPRequestHandler):
    objects: dict[str, bytes] = {}
    auth_headers: list[str] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_PUT(self) -> None:
        auth = self.headers.get("Authorization", "")
        self.auth_headers.append(auth)
        length = int(self.headers.get("Content-Length", "0"))
        self.objects[self.path] = self.rfile.read(length)
        self.send_response(200)
        self.end_headers()

    def do_GET(self) -> None:
        self.auth_headers.append(self.headers.get("Authorization", ""))
        if self.path not in self.objects:
            self.send_response(404)
            self.end_headers()
            return
        data = self.objects[self.path]
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self) -> None:
        self.send_response(200 if self.path in self.objects else 404)
        self.end_headers()

    def do_DELETE(self) -> None:
        if self.path in self.objects:
            del self.objects[self.path]
            self.send_response(204)
        else:
            self.send_response(404)
        self.end_headers()


class _StubProvider:
    def __init__(self, answers: dict[str, str]) -> None:
        self.model_id = "stub"
        self.revision = "v1"
        self._answers = answers

    def generate(self, prompt: str, **kwargs: Any) -> str:
        for k, v in self._answers.items():
            if k in prompt:
                return v
        return ""


class Phase08UnitTests(unittest.TestCase):
    def test_local_artifact_store_roundtrip_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "adapter"
            src.mkdir()
            (src / "adapter_config.json").write_text('{"r": 4}\n', encoding="utf-8")
            (src / "weights.bin").write_bytes(b"hello-weights")

            store = LocalArtifactStore(root / "store")
            manifest = store.put_directory("tenant-a/cand-1", src)
            dest = root / "restored"
            sha, size = store.get_directory("tenant-a/cand-1", dest)
            self.assertEqual(sha, manifest["adapter_sha256"])
            self.assertEqual(size, manifest["adapter_bytes"])
            self.assertTrue(store.exists("tenant-a/cand-1/weights.bin"))

            with self.assertRaises(ArtifactStorageError):
                store.exists("../escape.txt")

            # Tamper with stored file and verify integrity failure.
            (root / "store/tenant-a/cand-1/weights.bin").write_bytes(b"tampered")
            with self.assertRaises(ArtifactStorageError):
                store.get_directory("tenant-a/cand-1", root / "restored2")

            self.assertTrue(store.delete("tenant-a/cand-1/weights.bin"))
            self.assertFalse(store.delete("tenant-a/cand-1/missing.bin"))

    def test_s3_artifact_store_sigv4_and_ssrf_guard(self) -> None:
        with self.assertRaises(ArtifactStorageError):
            S3ArtifactStore(
                endpoint_url="http://127.0.0.1:9000",
                bucket="shift",
                access_key="ak",
                secret_key="sk",
                allow_loopback=False,
            )

        _FakeS3Handler.objects = {}
        _FakeS3Handler.auth_headers = []
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeS3Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "adapter"
                src.mkdir()
                (src / "adapter_model.safetensors").write_bytes(b"s3-tensor-bytes")
                (src / "adapter_config.json").write_text('{"r": 4}\n', encoding="utf-8")

                s3 = S3ArtifactStore(
                    endpoint_url=f"http://127.0.0.1:{port}",
                    bucket="shift-artifacts",
                    access_key="minioadmin",
                    secret_key="miniosecret",
                    prefix="prod",
                    allow_loopback=True,
                )
                manifest = s3.put_directory("cand-s3", src)
                self.assertTrue(
                    any(h.startswith("AWS4-HMAC-SHA256 ") for h in _FakeS3Handler.auth_headers)
                )
                self.assertTrue(s3.exists("cand-s3/adapter_config.json"))
                dest = Path(tmp) / "downloaded"
                got_sha, _ = s3.get_directory("cand-s3", dest)
                self.assertEqual(got_sha, manifest["adapter_sha256"])

                # Corrupt object in S3 and ensure verification rejects it.
                _FakeS3Handler.objects["/shift-artifacts/prod/cand-s3/adapter_config.json"] = (
                    b'{"r": 99}'
                )
                with self.assertRaises(ArtifactStorageError):
                    s3.get_directory("cand-s3", Path(tmp) / "downloaded2")

                self.assertTrue(s3.delete("cand-s3/adapter_config.json"))
                self.assertFalse(s3.exists("cand-s3/adapter_config.json"))
        finally:
            server.shutdown()
            server.server_close()

    def test_multi_metric_eval_and_structured_checks(self) -> None:
        self.assertTrue(check_structured_answer('```json\n{"b": 2, "a": 1}\n```', '{"a":1,"b":2}'))
        self.assertFalse(check_structured_answer("not json", '{"a":1}'))
        self.assertIsNone(check_structured_answer("Thursday", "Thursday"))

        qa = [
            QAItem("q1", "s1", "When is maintenance?", "Thursday"),
            QAItem("q2", "s1", "Return JSON config", '{"mode": "safe", "r": 4}'),
        ]
        prov = _StubProvider(
            {
                "When is maintenance?": "Maintenance occurs on Thursday morning",
                "Return JSON config": '{"r": 4, "mode": "safe"}',
            }
        )
        ev = evaluate_closed_book(
            prov,  # type: ignore[arg-type]
            qa,
            subject_id="stub",
            split="reward",
            dataset_version="dv1",
        )
        self.assertEqual(ev.num_correct, 0)
        self.assertEqual(ev.metadata["contains_gold_count"], 1)
        self.assertGreater(ev.metadata["mean_token_f1"], 0.6)
        self.assertEqual(ev.metadata["structured_total"], 1)
        self.assertEqual(ev.metadata["structured_pass_rate"], 1.0)

    def test_collate_padded_batch_and_device_guards(self) -> None:
        batch = collate_encoded_batch(
            [
                {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
                {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 5]},
            ],
            pad_token_id=9,
        )
        self.assertEqual(batch["input_ids"], [[1, 2, 3], [4, 5, 9]])
        self.assertEqual(batch["attention_mask"], [[1, 1, 1], [1, 1, 0]])
        self.assertEqual(batch["labels"], [[-100, 2, 3], [-100, 5, -100]])

        fake_torch = mock.Mock()
        fake_torch.cuda.is_available.return_value = False
        fake_torch.float32 = "fp32"
        fake_torch.bfloat16 = "bf16"
        fake_torch.float16 = "fp16"

        self.assertEqual(resolve_torch_device_and_dtype(fake_torch, "auto", "fp32")[0], "cpu")
        with self.assertRaises(ProviderError):
            resolve_torch_device_and_dtype(fake_torch, "cuda", "bf16")
        with self.assertRaises(ProviderError):
            resolve_torch_device_and_dtype(fake_torch, "cpu", "fp16")

        vllm = VLLMMultiLoRAProvider("http://127.0.0.1:8000", model_id="m", allow_network=False)
        with self.assertRaises(UnsupportedTrainingError):
            vllm.assert_trainable()
        with self.assertRaises(ProviderError):
            vllm.generate("hi")

    def test_oidc_jwt_and_rate_limiter(self) -> None:
        cfg = OIDCConfig(
            issuer="https://idp.example.test",
            audience="shift-api",
            hs256_secret="super-secret-signing-key-for-tests",
        )
        now = time.time()
        valid = mint_hs256_jwt(
            {
                "sub": "u1",
                "iss": cfg.issuer,
                "aud": cfg.audience,
                "exp": now + 300,
                "role": "viewer",
            },
            cfg.hs256_secret or "",
        )
        claims = verify_oidc_jwt(valid, cfg, now_epoch=now)
        self.assertEqual(claims["sub"], "u1")

        expired = mint_hs256_jwt(
            {"sub": "u1", "iss": cfg.issuer, "aud": cfg.audience, "exp": now - 120},
            cfg.hs256_secret or "",
        )
        with self.assertRaises(ValueError):
            verify_oidc_jwt(expired, cfg, now_epoch=now)

        wrong_aud = mint_hs256_jwt(
            {"sub": "u1", "iss": cfg.issuer, "aud": "other", "exp": now + 300},
            cfg.hs256_secret or "",
        )
        with self.assertRaises(ValueError):
            verify_oidc_jwt(wrong_aud, cfg, now_epoch=now)

        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
        limiter.check("k", now=1.0)
        limiter.check("k", now=2.0)
        with self.assertRaises(RateLimitExceeded):
            limiter.check("k", now=3.0)
        limiter.check("k", now=12.0)


if __name__ == "__main__":
    unittest.main()
