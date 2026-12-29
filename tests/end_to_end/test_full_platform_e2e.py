"""End-to-end platform tests covering new API routes, PDF connector, and headless browser UI."""

from __future__ import annotations

import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import uvicorn
from fastapi.testclient import TestClient

from shift.api import create_app
from shift.ingestion.enterprise import HtmlConnector, PdfConnector
from shift.registry import RegistryStore
from shift.sdk import ShiftClient
from shift.security import create_principal_token
from shift.workers import JobWorker

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DATASET = REPO_ROOT / "examples" / "knowledge"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_minimal_pdf(path: Path) -> None:
    """Write a minimal valid PDF 1.4 file with readable text for real pypdf verification."""
    stream = b"BT /F1 12 Tf 72 720 Td (Shift depot rule: spare seals live in bin 42.) Tj ET"
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
        + stream
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    body = b"%PDF-1.4\n"
    offsets = [0]
    for obj in objs:
        offsets.append(len(body))
        body += obj
    xref_pos = len(body)
    body += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii")
    for off in offsets[1:]:
        body += f"{off:010d} 00000 n \n".encode("ascii")
    body += (
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(body)


class FullPlatformE2ETests(unittest.TestCase):
    def test_connectors_pdf_feedback_policy_decision_pagination_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_file = root / "policy.pdf"
            _write_minimal_pdf(pdf_file)
            pdf_rec = PdfConnector(pdf_file).fetch().records[0]
            self.assertIn("bin 42", pdf_rec.text)

            html_file = root / "note.html"
            html_file.write_text(
                "<html><title>H</title><body><p>Depot note for test sync.</p></body></html>",
                encoding="utf-8",
            )
            self.assertIn("test sync", HtmlConnector(html_file).fetch().records[0].text)

            store = RegistryStore(root / "reg.sqlite")
            worker = JobWorker(store, work_root=root / "runs", default_snapshot_dir=root / "none")
            app = create_app(store, worker, allowed_data_roots=(root, EXAMPLE_DATASET))
            tc = TestClient(app)

            _, admin_tok = create_principal_token(
                store, principal_id="adm", tenant="acme", role="admin", display_name="Admin"
            )

            def transport(method: str, path: str, body, headers):
                resp = tc.request(method, path, json=body, headers=headers)
                return resp.status_code, resp.text

            client = ShiftClient("http://testserver", token=admin_tok, transport=transport)

            # Register & sync real PDF + HTML connectors.
            c_pdf = client.connectors.register(
                connector_type="pdf", name="rules-pdf", config={"path": str(pdf_file)}
            )
            synced = client.connectors.sync(c_pdf["connector_id"])
            self.assertEqual(synced["last_sync_summary"]["accepted"], 1)
            self.assertEqual(len(client.connectors.list(limit=10, offset=0)), 1)

            # Submit & review feedback.
            fb = client.submit_feedback(
                source_id="fb-e2e", title="Fix", text="Shelf moved to violet.", authorized=True
            )
            rev = client.review_feedback(fb["feedback_id"], status="approved", note="verified")
            self.assertEqual(rev["status"], "approved")

            # Learning policy update & decision engine check.
            pol = client.update_learning_policy(
                {
                    "min_quality_score": 0.4,
                    "min_records_for_adaptation": 1,
                    "max_records_per_cycle": 10,
                    "max_estimated_seconds": 300.0,
                    "trigger_mode": "manual",
                    "allow_scheduled_triggers": False,
                    "allow_feedback_triggers": False,
                    "require_human_approval": True,
                    "prefer_retrieval_for_ephemeral": True,
                }
            )
            self.assertEqual(pol["max_records_per_cycle"], 10)
            dec = client.evaluate_decision(
                {
                    "source_id": "new-1",
                    "title": "New",
                    "text": "Fresh verified depot policy update.",
                }
            )
            self.assertEqual(dec["action"], "adapt_weights")

            # Prometheus metrics endpoint returns real counters.
            m_resp = tc.get("/metrics", headers={"Authorization": f"Bearer {admin_tok}"})
            self.assertEqual(m_resp.status_code, 200)
            self.assertIn('shift_connectors_total{tenant="acme"} 1', m_resp.text)

    def test_dashboard_renders_live_health_in_headless_browser(self):
        browser = shutil.which("msedge") or shutil.which("chrome")
        if not browser:
            for candidate in (
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            ):
                if Path(candidate).exists():
                    browser = candidate
                    break
        if not browser:
            self.skipTest("No local Chrome/Edge binary available for headless browser check")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = RegistryStore(root / "reg.sqlite")
            worker = JobWorker(store, work_root=root / "runs", default_snapshot_dir=root / "none")
            app = create_app(store, worker, allowed_data_roots=(root,))
            port = _free_port()
            config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            try:
                for _ in range(30):
                    if server.started:
                        break
                    time.sleep(0.1)
                proc = subprocess.run(
                    [
                        browser,
                        "--headless=new",
                        "--disable-gpu",
                        "--no-sandbox",
                        "--virtual-time-budget=3000",
                        "--dump-dom",
                        f"http://127.0.0.1:{port}/dashboard",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("Backend Healthy", proc.stdout)
                self.assertIn("Real-World Benchmark Comparison", proc.stdout)
                self.assertIn("Serving &amp; Routes", proc.stdout)
                self.assertIn("Active Ephemeral Session LoRAs", proc.stdout)
                self.assertIn("Canary / Shadow Slot Comparison", proc.stdout)
                self.assertIn("Data Connectors", proc.stdout)
                self.assertIn("Sequential Retention Runs", proc.stdout)
            finally:
                server.should_exit = True
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
