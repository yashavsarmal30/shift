"""Unit tests for enterprise connectors (HTML, HTTP, optional PDF/PostgreSQL)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from shift.ingestion.connectors import ImportCursor, IngestionError
from shift.ingestion.enterprise import (
    AuthenticatedHttpConnector,
    HtmlConnector,
    PdfConnector,
    PostgresConnector,
)


class EnterpriseConnectorsTests(unittest.TestCase):
    def test_html_connector_strips_scripts_and_styles(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "doc.html"
            p.write_text(
                "<html><head><title>Ops Note</title><style>body{color:red}</style></head>"
                "<body><script>alert('xss')</script><p>Gate 9 uses blue seals.</p></body></html>",
                encoding="utf-8",
            )
            rec = HtmlConnector(p).fetch().records[0]
            self.assertEqual(rec.title, "Ops Note")
            self.assertIn("Gate 9 uses blue seals", rec.text)
            self.assertNotIn("alert", rec.text)
            self.assertNotIn("color:red", rec.text)

    def test_http_connector_guards_and_loopback_pagination(self):
        with self.assertRaises(IngestionError):
            AuthenticatedHttpConnector("http://127.0.0.1:9999/items")
        with self.assertRaises(IngestionError):
            AuthenticatedHttpConnector("http://10.0.0.5/items")
        with self.assertRaises(IngestionError):
            AuthenticatedHttpConnector("https://example.com/items", allow_network=False).fetch()

        items = [
            {"source_id": "h1", "title": "H1", "text": "Row one factual content."},
            {"source_id": "h2", "title": "H2", "text": "Row two factual content."},
        ]
        seen_auth: list[str] = []

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return None

            def do_GET(self):
                seen_auth.append(self.headers.get("Authorization", ""))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if "offset=0" in self.path:
                    payload = {"items": items[:1]}
                else:
                    payload = {"items": items[1:]}
                self.wfile.write(json.dumps(payload).encode("utf-8"))

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with mock.patch.dict(os.environ, {"SHIFT_TEST_TOKEN": "tok-secret-value"}):
                conn = AuthenticatedHttpConnector(
                    f"http://127.0.0.1:{port}/items",
                    token_env_var="SHIFT_TEST_TOKEN",
                    allow_network=True,
                    allow_loopback=True,
                )
                b1 = conn.fetch(cursor=ImportCursor(offset=0), limit=1)
                self.assertEqual(len(b1.records), 1)
                self.assertTrue(b1.has_more)
                b2 = conn.fetch(cursor=b1.next_cursor, limit=1)
                self.assertEqual(b2.records[0].source_id, "h2")
                self.assertEqual(seen_auth[0], "Bearer tok-secret-value")
        finally:
            server.shutdown()
            server.server_close()

    def test_optional_pdf_and_postgres_report_honest_unavailability(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_pdf = Path(tmp) / "doc.pdf"
            fake_pdf.write_bytes(b"%PDF-1.4")
            with mock.patch.dict(sys.modules, {"pypdf": None}):
                with self.assertRaises(IngestionError) as e_pdf:
                    PdfConnector(fake_pdf).fetch()
                self.assertIn("unavailable", str(e_pdf.exception).lower())

        with mock.patch.dict(sys.modules, {"psycopg": None}):
            with self.assertRaises(IngestionError):
                PostgresConnector(
                    dsn_env_var="SHIFT_PG_DSN", query="SELECT 1", allow_network=True
                ).fetch()
        with self.assertRaises(IngestionError):
            PostgresConnector(dsn_env_var="SHIFT_PG_DSN", query="SELECT 1").fetch()


if __name__ == "__main__":
    unittest.main()
