"""Offline tests for the data download helpers (no network)."""

import json
import os
import sys
from unittest import mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

import hellaswag  # noqa: E402
import utils  # noqa: E402


class _FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.headers = {"content-length": str(len(body))}
        self.raw = mock.Mock()
        self.raw.tell.return_value = len(body)

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code} Error")

    def iter_content(self, chunk_size=1024):
        yield self._body


def test_download_file_refuses_404(tmp_path):
    out = tmp_path / "x.jsonl"
    with mock.patch.object(
        utils.requests, "get", return_value=_FakeResponse(404, b"404: Not Found")
    ):
        with pytest.raises(Exception):
            utils.download_file("http://example/x", str(out))
    assert not out.exists()
    assert not os.path.exists(str(out) + ".part")


def test_download_file_refuses_empty_and_cleans_up(tmp_path):
    out = tmp_path / "x.bin"
    with mock.patch.object(utils.requests, "get", return_value=_FakeResponse(200, b"")):
        with pytest.raises(RuntimeError):
            utils.download_file("http://example/x", str(out))
    assert not out.exists()
    assert not os.path.exists(str(out) + ".part")


def test_download_file_success_renames(tmp_path):
    out = tmp_path / "x.bin"
    with mock.patch.object(
        utils.requests, "get", return_value=_FakeResponse(200, b"abc")
    ):
        utils.download_file("http://example/x", str(out))
    assert out.read_bytes() == b"abc"
    assert not os.path.exists(str(out) + ".part")


def test_download_file_gzip_encoded_content_length_is_compressed_size(tmp_path):
    """Content-Length is the gzip size; iter_content yields the decoded body."""
    import gzip
    import http.server
    import threading
    from typing import Any

    body = b"hello world " * 1000
    gz = gzip.compress(body)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(gz)))
            self.end_headers()
            self.wfile.write(gz)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out = tmp_path / "x.bin"
        utils.download_file(f"http://127.0.0.1:{server.server_port}/x", str(out))
    finally:
        server.shutdown()
        server.server_close()
    assert len(gz) != len(body)
    assert out.read_bytes() == body
    assert not os.path.exists(str(out) + ".part")


def test_download_file_refuses_truncated_identity_body(tmp_path):
    out = tmp_path / "x.bin"
    resp = _FakeResponse(200, b"abc")
    resp.headers["content-length"] = "10"  # advertised 10, only 3 on the wire
    with mock.patch.object(utils.requests, "get", return_value=resp):
        with pytest.raises(RuntimeError, match="short download"):
            utils.download_file("http://example/x", str(out))
    assert not out.exists()
    assert not os.path.exists(str(out) + ".part")


def _row(label):
    return {
        "ind": 1,
        "activity_label": "a",
        "ctx_a": "A",
        "ctx_b": "b",
        "ctx": "A b",
        "split": "val",
        "split_type": "indomain",
        "label": label,
        "endings": ["w", "x", "y", "z"],
        "source_id": "s",
    }


def test_rows_to_jsonl_casts_label_to_int(tmp_path):
    out = tmp_path / "v.jsonl"
    n = hellaswag.rows_to_jsonl([_row("2"), _row("0")], str(out))
    assert n == 2
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [e["label"] for e in lines] == [2, 0]
    assert all(isinstance(e["label"], int) for e in lines)
    assert lines[0]["endings"] == ["w", "x", "y", "z"]


def test_rows_to_jsonl_empty_test_label(tmp_path):
    out = tmp_path / "t.jsonl"
    hellaswag.rows_to_jsonl([_row("")], str(out))
    assert json.loads(out.read_text())["label"] == -1


def test_rows_to_jsonl_refuses_no_rows(tmp_path):
    out = tmp_path / "e.jsonl"
    with pytest.raises(RuntimeError):
        hellaswag.rows_to_jsonl([], str(out))
    assert not out.exists()
