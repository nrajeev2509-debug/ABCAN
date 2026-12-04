"""
Category 4 — Integration Tests: FastAPI Backend API
Tests endpoints using urllib.request directly (no external httpx/httpx2 dependency).
"""
import sys
import json
import urllib.request
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PDB_PATH = ROOT / "data" / "1AHW.pdb"


def _make_multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    lines = []
    for k, v in fields.items():
        lines.append(f"--{boundary}".encode("utf-8"))
        lines.append(f'Content-Disposition: form-data; name="{k}"\r\n'.encode("utf-8"))
        lines.append(str(v).encode("utf-8"))
    for k, (filename, content) in files.items():
        lines.append(f"--{boundary}".encode("utf-8"))
        lines.append(f'Content-Disposition: form-data; name="{k}"; filename="{filename}"'.encode("utf-8"))
        lines.append(b"Content-Type: chemical/x-pdb\r\n")
        lines.append(content)
    lines.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"\r\n".join(lines)
    content_type = f"multipart/form-data; boundary={boundary}"
    return body, content_type


class TestBackendAPI:
    def test_health_endpoint(self, backend_server):
        url = f"{backend_server.base_url}/health"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert data["service"] == "enhanced-abcan"

    def test_root_endpoint(self, backend_server):
        url = f"{backend_server.base_url}/"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Enhanced abCAN" in html

        api_url = f"{backend_server.base_url}/api"
        with urllib.request.urlopen(urllib.request.Request(api_url, method="GET"), timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert "endpoints" in data
            assert "/predict" in data["endpoints"].values()

    def test_predict_enhanced(self, backend_server):
        url = f"{backend_server.base_url}/predict"
        pdb_bytes = PDB_PATH.read_bytes()
        fields = {
            "chains_info": "AB_C",
            "mutation_info": "TC110A,KC111A",
            "use_enhancements": "true"
        }
        files = {"pdb_file": ("1AHW.pdb", pdb_bytes)}
        body, ct = _make_multipart(fields, files)

        req = urllib.request.Request(url, data=body, headers={"Content-Type": ct}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert "ddg" in data
            assert data["unit"] == "kcal/mol"
            assert data["use_enhancements"] is True
            assert abs(data["ddg"] - 1.855) < 0.05

    def test_predict_baseline(self, backend_server):
        url = f"{backend_server.base_url}/predict"
        pdb_bytes = PDB_PATH.read_bytes()
        fields = {
            "chains_info": "AB_C",
            "mutation_info": "TC110A,KC111A",
            "use_enhancements": "false"
        }
        files = {"pdb_file": ("1AHW.pdb", pdb_bytes)}
        body, ct = _make_multipart(fields, files)

        req = urllib.request.Request(url, data=body, headers={"Content-Type": ct}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert "ddg" in data
            assert data["use_enhancements"] is False
            assert abs(data["ddg"] - 1.996) < 0.01

    def test_predict_empty_chains_returns_400(self, backend_server):
        url = f"{backend_server.base_url}/predict"
        pdb_bytes = PDB_PATH.read_bytes()
        fields = {
            "chains_info": "  ",
            "mutation_info": "TC110A,KC111A",
        }
        files = {"pdb_file": ("1AHW.pdb", pdb_bytes)}
        body, ct = _make_multipart(fields, files)

        req = urllib.request.Request(url, data=body, headers={"Content-Type": ct}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 400

    def test_predict_empty_pdb_returns_400(self, backend_server):
        url = f"{backend_server.base_url}/predict"
        fields = {
            "chains_info": "AB_C",
            "mutation_info": "TC110A,KC111A",
        }
        files = {"pdb_file": ("1AHW.pdb", b"")}
        body, ct = _make_multipart(fields, files)

        req = urllib.request.Request(url, data=body, headers={"Content-Type": ct}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 400
