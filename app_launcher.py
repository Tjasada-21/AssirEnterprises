from __future__ import annotations

import atexit
import inspect
import json
import multiprocessing
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.request import urlopen

import scan_title

DEFAULT_MODEL = 'qwen3.5:4b'
_OLLAMA_PROC: subprocess.Popen[bytes] | None = None


def _app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _pick_free_port(preferred: int, fallback_end: int) -> int:
    for port in range(preferred, fallback_end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stop_bundled_ollama() -> None:
    global _OLLAMA_PROC
    proc = _OLLAMA_PROC
    _OLLAMA_PROC = None
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _wait_ollama_ready(base_url: str, timeout_sec: float = 25.0) -> list[str] | None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urlopen(f"{base_url}/api/tags", timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return [
                        m.get("name", "")
                        for m in (data.get("models") or [])
                        if isinstance(m, dict)
                    ]
        except Exception:
            time.sleep(0.3)
    return None


def _resolve_models_dir(base: Path) -> Path:
    local_models = base / "models"
    if (local_models / "manifests").is_dir() and any((local_models / "manifests").rglob("*")):
        return local_models
    try:
        local_models.mkdir(parents=True, exist_ok=True)
        probe = local_models / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return local_models
    except OSError:
        user_models = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "TitlePlotter" / "models"
        user_models.mkdir(parents=True, exist_ok=True)
        return user_models


def _start_bundled_ai() -> int:
    global _OLLAMA_PROC
    base = _app_dir()
    bundled_exe = base / "ollama" / "ollama.exe"
    models_dir = _resolve_models_dir(base)

    ollama_exe = bundled_exe if bundled_exe.is_file() else (
        Path(shutil.which("ollama")) if shutil.which("ollama") else None
    )
    if ollama_exe is None:
        print("[WARN] Bundled ollama.exe not found — running with RapidOCR only.")
        return 11434

    ollama_port = _pick_free_port(11435, 11460)
    ollama_url = f"http://127.0.0.1:{ollama_port}"

    env = os.environ.copy()
    env["OLLAMA_HOST"] = f"127.0.0.1:{ollama_port}"
    env["OLLAMA_MODELS"] = str(models_dir)
    env["OLLAMA_FLASH_ATTENTION"] = "1"
    env["OLLAMA_KEEP_ALIVE"] = "30m"

    print(f"[INFO] Starting bundled Vision AI engine on {ollama_url}...")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    _OLLAMA_PROC = subprocess.Popen(
        [str(ollama_exe), "serve"],
        cwd=str(ollama_exe.parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    atexit.register(_stop_bundled_ollama)

    models = _wait_ollama_ready(ollama_url, timeout_sec=25.0)
    if models is None:
        print("[WARN] Bundled Ollama did not respond in time; continuing with RapidOCR.")
        return ollama_port

    base_family = DEFAULT_MODEL.split(":")[0].lower()
    has_model = any(
        m.lower() == DEFAULT_MODEL.lower() or m.lower().startswith(base_family + ":")
        for m in models
    )
    if not has_model:
        print(f"[INFO] First-time setup: downloading {DEFAULT_MODEL} into {models_dir}...")
        print("       This happens only once; please keep this window open until 100%.")
        subprocess.run([str(ollama_exe), "pull", DEFAULT_MODEL], env=env, check=False)

    return ollama_port


def _open_browser_when_ready(port: int) -> None:
    url = f"http://127.0.0.1:{port}"
    health_url = f"{url}/health"
    for _ in range(80):
        try:
            with urlopen(health_url, timeout=1) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.25)


def main() -> int:
    multiprocessing.freeze_support()
    ollama_port = _start_bundled_ai()
    scan_title.OLLAMA_CHAT_URL = f"http://127.0.0.1:{ollama_port}/api/chat"
    scan_title.OLLAMA_TAGS_URL = f"http://127.0.0.1:{ollama_port}/api/tags"
    if hasattr(scan_title, "_CACHED_OLLAMA_MODELS"):
        scan_title._CACHED_OLLAMA_MODELS = (0.0, [])

    web_port = _pick_free_port(getattr(scan_title, "DEFAULT_PORT", 8765), 8799)
    print(f"[INFO] Opening Land Title Plotter at http://127.0.0.1:{web_port}")
    threading.Thread(target=_open_browser_when_ready, args=(web_port,), daemon=True).start()

    try:
        sig = inspect.signature(scan_title.serve)
        if "host" in sig.parameters:
            scan_title.serve(port=web_port, host="127.0.0.1")
        else:
            scan_title.serve(web_port)
    finally:
        _stop_bundled_ollama()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
