"""
Shared fixtures and helpers for abCAN test suite.
"""
import os
import sys
import time
import signal
import socket
import subprocess
import threading
import contextlib
from pathlib import Path

import pytest
import torch

# ── project root on sys.path ──────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── well-known paths ───────────────────────────────────────────────────────────
CKPT_DIR        = ROOT / "ckpt"
DATA_DIR        = ROOT / "data"
PRETRAINED_CKPT = CKPT_DIR / "pre-trained_model.pt"
EGN_BEST_CKPT   = CKPT_DIR / "egn_best_model.pt"
CACHE_308       = DATA_DIR / "precomputed_baseline_data_308.pt"
PDB_1AHW        = DATA_DIR / "1AHW.pdb"

BACKEND_PORT = 8777          # use a dedicated port so we don't clash with the main server


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _wait_for_port(host: str, port: int, timeout: float = 25.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _port_open(host, port):
            return True
        time.sleep(0.3)
    return False


# ── module-scoped model fixtures ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def baseline_model():
    """Load baseline (pre-trained) model once per test module."""
    from scripts.predict_utils import load_abcan_model
    model, config, device, residual_head, alpha = load_abcan_model(
        use_enhancements=False, seed=42
    )
    return model, config, device, residual_head, alpha


@pytest.fixture(scope="module")
def enhanced_model():
    """Load EGN-residual enhanced model once per test module."""
    from scripts.predict_utils import load_abcan_model
    model, config, device, residual_head, alpha = load_abcan_model(
        use_enhancements=True, seed=42
    )
    return model, config, device, residual_head, alpha


@pytest.fixture(scope="module")
def cache_308():
    """Load the 308-record precomputed feature cache."""
    if not CACHE_308.exists():
        pytest.skip(f"Cache {CACHE_308} not found")
    return torch.load(str(CACHE_308), map_location="cpu")


# ── subprocess backend server ─────────────────────────────────────────────────

class BackendServer:
    """Start the FastAPI backend in a subprocess; stop it on teardown."""

    def __init__(self, port: int = BACKEND_PORT):
        self.port = port
        self.proc: subprocess.Popen | None = None

    def start(self):
        if _port_open("127.0.0.1", self.port):
            # already running (e.g. the main dev server)
            return
        self.proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn",
                "backend:app",
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--no-access-log",
            ],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if not _wait_for_port("127.0.0.1", self.port, timeout=35):
            self.stop()
            raise RuntimeError(f"Backend did not start on port {self.port}")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


@pytest.fixture(scope="module")
def backend_server():
    """Start a backend server subprocess for the duration of a test module."""
    server = BackendServer()
    server.start()
    yield server
    server.stop()
