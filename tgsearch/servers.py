import ctypes
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import DEVICE, LLAMA_DIR, LOG_DIR

_PR_SET_PDEATHSIG = 1
_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
# PR_SET_PDEATHSIG fires when the *thread* that forked the child exits, not the process. MCP tools run on
# worker threads that idle out after ~10 s, so every child is forked from this one lifelong thread.
_SPAWNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tgsearch-spawner")


def _die_with_parent() -> None:
    _LIBC.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)


def spawn(command: list[str], **popen_kwargs) -> subprocess.Popen:
    """Starts a child that gets SIGTERM when this process dies, whichever thread asks for it."""
    return _SPAWNER.submit(subprocess.Popen, command, preexec_fn=_die_with_parent, **popen_kwargs).result()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServer:
    """A private llama-server child that serves one model."""

    def __init__(self, model: Path, mode: str, device: str = DEVICE, parallel: int = 8):
        self.model, self.mode, self.device, self.parallel = model, mode, device, parallel
        self.port = _free_port()
        self.proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _command(self) -> list[str]:
        role = ["--embedding", "--pooling", "cls"] if self.mode == "embed" else ["--reranking", "--pooling", "rank"]
        gpu = ["--device", "none", "-ngl", "0"] if self.device == "cpu" else ["--device", self.device, "-ngl", "99"]
        # Every input is unique, so the default 8 GB RAM prompt cache only grows and slows each request.
        no_cache = ["--cache-ram", "0", "--no-cache-prompt"]
        return [str(LLAMA_DIR / "llama-server"), "-m", str(self.model), *role, *gpu, *no_cache,
                "-c", "32768", "-b", "8192", "-ub", "8192", "--parallel", str(self.parallel),
                "--host", "127.0.0.1", "--port", str(self.port)]

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, timeout: float = 180) -> "LlamaServer":
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = open(LOG_DIR / f"llama-{self.mode}.log", "ab")
        env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_DIR), "RADV_PERFTEST": "nogttspill"}
        self.proc = spawn(self._command(), stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=env)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.alive():
                raise RuntimeError(f"llama-server exited early; see {log.name}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as resp:
                    if resp.status == 200:
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"llama-server did not become healthy in {timeout}s")

    def stop(self) -> None:
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.proc is not None:
            self.proc.poll()
        self.proc = None

    def __enter__(self) -> "LlamaServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


class ModelService:
    """One server per model for a long-lived process: started once on first use, restarted if it died."""

    def __init__(self, factory: Callable[[], LlamaServer]):
        self._factory = factory
        self._server: LlamaServer | None = None
        self._lock = threading.Lock()

    def url(self) -> str:
        with self._lock:
            if self._server is None or not self._server.alive():
                if self._server is not None:
                    self._server.stop()
                self._server = self._factory()
            return self._server.url

    def close(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.stop()
                self._server = None
