from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

APP_NAME = "TitlePlotter"
APP_VERSION = "1.0.0"
DEFAULT_MODEL = "qwen3.5:4b"
MODEL_FALLBACK_ORDER = (
    "qwen3.5:4b",
    "qwen3.5:4b-q4_K_M",
    "qwen3-vl:4b",
    "qwen3.5:2b",
    "qwen2.5vl:3b",
    "glm-ocr:latest",
)
OLLAMA_ZIP_URL = "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip"

RESOURCE_HELPER_PY = r"""def _resource_path(filename: str) -> Path:
    if getattr(sys, "frozen", False):
        exe_local = Path(sys.executable).resolve().parent / filename
        if exe_local.is_file():
            return exe_local
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = Path(meipass) / filename
            if bundled.is_file():
                return bundled
    return Path(__file__).resolve().with_name(filename)
"""

LAUNCHER_TEMPLATE_PY = r"""from __future__ import annotations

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

DEFAULT_MODEL = __DEFAULT_MODEL__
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
"""


def ensure_sys_import(text: str) -> str:
    tree = ast.parse(text)
    has_sys = any(
        isinstance(node, ast.Import) and any(a.name == "sys" for a in node.names)
        for node in tree.body
    )
    if has_sys:
        return text
    insert_at = 0
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            insert_at = node.end_lineno or node.lineno
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if insert_at == 0:
                insert_at = node.lineno - 1
            break
    lines = text.splitlines()
    lines.insert(insert_at, "import sys")
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def prepare_scan_title(scan_py: Path) -> None:
    raw = scan_py.read_text(encoding="utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")

    text = ensure_sys_import(text)

    if "def _resource_path(" not in text:
        anchor = "DEFAULT_PORT ="
        if anchor not in text:
            raise RuntimeError("Could not locate DEFAULT_PORT in scan_title.py")
        text = text.replace(anchor, RESOURCE_HELPER_PY + "\n\n" + anchor, 1)

    text = text.replace(
        'Path(__file__).resolve().with_name("template_lmb.dxf")',
        '_resource_path("template_lmb.dxf")',
    )
    text = text.replace(
        'Path(__file__).resolve().with_name("index.html")',
        '_resource_path("index.html")',
    )

    if '"/index.html"' not in text:
        get_re = re.compile(
            r"^[ \t]*def do_GET\(self\) -> None:[\s\S]*?(?=\n\n[ \t]*def do_POST\()",
            re.MULTILINE,
        )
        new_get = (
            "    def do_GET(self) -> None:\n"
            "        path_only = urlsplit(self.path).path\n"
            '        if self.headers.get("Origin") is not None and self._allowed_origin() is None:\n'
            '            self._send_json(403, {"error": "Origin not allowed."})\n'
            '        elif path_only in {"", "/", "/index.html"}:\n'
            '            html_path = _resource_path("index.html")\n'
            "            if not html_path.is_file():\n"
            '                self._send_json(404, {"error": "index.html not found"})\n'
            "                return\n"
            "            body = html_path.read_bytes()\n"
            "            self.send_response(200)\n"
            '            self.send_header("Content-Type", "text/html; charset=utf-8")\n'
            '            self.send_header("Content-Length", str(len(body)))\n'
            '            self.send_header("Cache-Control", "no-store")\n'
            "            self.end_headers()\n"
            "            self.wfile.write(body)\n"
            '        elif path_only == "/favicon.ico":\n'
            "            self.send_response(204)\n"
            "            self.end_headers()\n"
            '        elif path_only == "/health":\n'
            '            self._send_json(200, {"ok": True})\n'
            '        elif path_only == "/ollama/models":\n'
            "            self._send_json(200, _ollama_model_catalog())\n"
            "        else:\n"
            '            self._send_json(404, {"error": "Not found"})'
        )
        text, cnt = get_re.subn(lambda _: new_get, text, count=1)
        if cnt != 1:
            raise RuntimeError("Could not update do_GET in scan_title.py")

    compile(text, str(scan_py), "exec")
    scan_py.write_text(text.replace("\n", nl), encoding="utf-8")
    print(f"[OK] Prepared {scan_py.name}")


def prepare_index_html(index_html: Path) -> None:
    raw = index_html.read_text(encoding="utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")

    if "const API_BASE =" not in text:
        api_base_decl = (
            '    const API_BASE =\n'
            '      (window.location.protocol === "http:" || window.location.protocol === "https:")\n'
            '        ? window.location.origin\n'
            '        : "http://127.0.0.1:8765";\n\n'
        )
        for anchor in (
            '    const AI_PROOFREAD_API_URL = "http://127.0.0.1:8765/ai-proofread";',
            '    const SCAN_API_URL = "http://127.0.0.1:8765/scan";',
        ):
            if anchor in text:
                text = text.replace(anchor, api_base_decl + anchor, 1)
                break

    for var_name, endpoint in (
        ("AI_PROOFREAD_API_URL", "/ai-proofread"),
        ("SCAN_API_URL", "/scan"),
        ("CORRECT_API_URL", "/correct"),
        ("DEEP_READ_API_URL", "/deep-read"),
        ("OLLAMA_MODELS_API_URL", "/ollama/models"),
        ("GE_DXF_API_URL", "/export-ge-dxf"),
        ("GE_SHEET_GEOMETRY_API_URL", "/ge-sheet-geometry"),
    ):
        text = text.replace(
            f'const {var_name} = "http://127.0.0.1:8765{endpoint}";',
            f'const {var_name} = `${{API_BASE}}{endpoint}`;',
        )

    index_html.write_text(text.replace("\n", nl), encoding="utf-8")
    print(f"[OK] Prepared {index_html.name} (dynamic API_BASE)")


def download_portable_ollama(cache_dir: Path, dest_ollama_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "ollama-windows-amd64.zip"
    if not zip_path.is_file() or zip_path.stat().st_size < 10_000_000:
        print(f"[DOWNLOAD] Fetching portable Ollama Windows archive:\n           {OLLAMA_ZIP_URL}")
        req = Request(OLLAMA_ZIP_URL, headers={"User-Agent": "TitlePlotter-Builder/1.0"})
        tmp_path = zip_path.with_suffix(".part")
        with urlopen(req, timeout=300) as resp, tmp_path.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    print(f"\r           {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
        print()
        tmp_path.replace(zip_path)
    else:
        print(f"[CACHE] Reusing cached {zip_path.name}")

    if dest_ollama_dir.exists():
        shutil.rmtree(dest_ollama_dir)
    dest_ollama_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] Unpacking portable Ollama into {dest_ollama_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_ollama_dir)
    if not (dest_ollama_dir / "ollama.exe").is_file():
        found_exe = next(dest_ollama_dir.rglob("ollama.exe"), None)
        if not found_exe:
            raise RuntimeError(f"Expected ollama.exe inside {dest_ollama_dir} after extraction.")
    print("[OK] Bundled portable Ollama runtime.")


def _model_manifest_relpath(model_name: str) -> Path:
    name_part, _, tag_part = model_name.partition(":")
    tag = tag_part or "latest"
    if "/" in name_part:
        return Path("manifests") / "registry.ollama.ai" / name_part / tag
    return Path("manifests") / "registry.ollama.ai" / "library" / name_part / tag


def detect_local_vision_model(requested: str | None = None) -> tuple[str, Path, Path]:
    src_root = Path(os.environ.get("OLLAMA_MODELS") or (Path.home() / ".ollama" / "models"))
    candidates = [requested] if requested else list(MODEL_FALLBACK_ORDER)
    for cand in candidates:
        if not cand:
            continue
        rel = _model_manifest_relpath(cand)
        manifest = src_root / rel
        if manifest.is_file():
            return cand, src_root, rel
    raise FileNotFoundError(
        f"No local Ollama vision model found under {src_root}.\n"
        f"Run `ollama pull {requested or DEFAULT_MODEL}` first, or build with `--slim`."
    )


def copy_ollama_model(model_name: str, src_root: Path, rel_manifest: Path, dest_models_dir: Path) -> None:
    src_manifest = src_root / rel_manifest
    manifest_data = json.loads(src_manifest.read_text(encoding="utf-8"))
    digests: list[str] = []
    cfg = manifest_data.get("config")
    if isinstance(cfg, dict) and isinstance(cfg.get("digest"), str):
        digests.append(cfg["digest"])
    for layer in manifest_data.get("layers") or []:
        if isinstance(layer, dict) and isinstance(layer.get("digest"), str):
            digests.append(layer["digest"])

    dst_manifest = dest_models_dir / rel_manifest
    dst_manifest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_manifest, dst_manifest)

    dst_blobs = dest_models_dir / "blobs"
    dst_blobs.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    for digest in dict.fromkeys(digests):
        blob_name = digest.replace(":", "-")
        src_blob = src_root / "blobs" / blob_name
        if not src_blob.is_file():
            raise FileNotFoundError(f"Missing model blob: {src_blob}")
        dst_blob = dst_blobs / blob_name
        if not dst_blob.is_file() or dst_blob.stat().st_size != src_blob.stat().st_size:
            shutil.copy2(src_blob, dst_blob)
        total_bytes += src_blob.stat().st_size

    print(f"[OK] Bundled model '{model_name}' ({total_bytes / 1e9:.2f} GB) into {dest_models_dir}")


def write_inno_setup_script(root: Path, dist_app_dir: Path, slim: bool) -> Path:
    iss_path = root / f"{APP_NAME}_AllInOne.iss"
    installer_base = f"{APP_NAME}_Setup_Slim" if slim else f"{APP_NAME}_Setup_FullOffline"
    out_dir = root / "installer_output"
    out_dir.mkdir(exist_ok=True)

    spanning_block = (
        "DiskSpanning=no\n"
        if slim
        else "DiskSpanning=yes\nDiskSliceSize=max\nSlicesPerDisk=1\n"
    )
    iss_text = f"""; All-in-One Windows Installer for {APP_NAME}
[Setup]
AppId={{{{7B4F0F21-8E11-4E53-9A7D-2F6C5D3B8A11}}}}
AppName=Philippine Land Title Plotter (AI Scanner)
AppVersion={APP_VERSION}
DefaultDirName={{autopf}}\\{APP_NAME}
DefaultGroupName=Land Title Plotter
OutputDir={out_dir}
OutputBaseFilename={installer_base}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
{spanning_block}
[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "{dist_app_dir}\\*"; DestDir: "{{app}}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{{group}}\\Land Title Plotter"; Filename: "{{app}}\\{APP_NAME}.exe"
Name: "{{group}}\\Uninstall Land Title Plotter"; Filename: "{{uninstallexe}}"
Name: "{{autodesktop}}\\Land Title Plotter"; Filename: "{{app}}\\{APP_NAME}.exe"; Tasks: desktopicon

[Run]
Filename: "{{app}}\\{APP_NAME}.exe"; Description: "Launch Land Title Plotter now"; Flags: nowait postinstall skipifsilent
"""
    iss_path.write_text(iss_text, encoding="utf-8")
    print(f"[OK] Wrote Inno Setup script: {iss_path.name}")
    return iss_path


def find_iscc() -> Path | None:
    found = shutil.which("ISCC") or shutil.which("iscc")
    if found:
        return Path(found)
    for base in (
        os.environ.get("ProgramFiles(x86)", ""),
        os.environ.get("ProgramFiles", ""),
        os.environ.get("LOCALAPPDATA", ""),
    ):
        if not base:
            continue
        for sub in ("Inno Setup 6", "Programs\\Inno Setup 6"):
            cand = Path(base) / sub / "ISCC.exe"
            if cand.is_file():
                return cand
    return None


def main() -> int:
    root = Path(__file__).resolve().parent
    args = sys.argv[1:]
    slim = "--slim" in args
    requested_model: str | None = None
    if "--model" in args:
        idx = args.index("--model")
        if idx + 1 < len(args):
            requested_model = args[idx + 1].strip()

    scan_py = root / "scan_title.py"
    index_html = root / "index.html"
    template_dxf = root / "template_lmb.dxf"

    missing = [p.name for p in (scan_py, index_html, template_dxf) if not p.is_file()]
    if missing:
        print(f"[ERROR] Missing required file(s) in {root}: {', '.join(missing)}")
        return 1

    if slim:
        chosen_model = requested_model or DEFAULT_MODEL
        src_root = rel_manifest = None
    else:
        chosen_model, src_root, rel_manifest = detect_local_vision_model(requested_model)
        print(f"[OK] Found local Vision model to bundle: {chosen_model}")

    prepare_scan_title(scan_py)
    prepare_index_html(index_html)

    launcher_path = root / "app_launcher.py"
    launcher_path.write_text(
        LAUNCHER_TEMPLATE_PY.replace("__DEFAULT_MODEL__", repr(chosen_model)),
        encoding="utf-8",
    )
    print(f"[OK] Wrote {launcher_path.name} (default model: {chosen_model})")

    sep = ";" if os.name == "nt" else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--console",
        "--name",
        APP_NAME,
        f"--add-data={index_html}{sep}.",
        f"--add-data={template_dxf}{sep}.",
        "--collect-all",
        "rapidocr_onnxruntime",
        "--collect-all",
        "onnxruntime",
        "--collect-data",
        "spellchecker",
        "--collect-all",
        "ezdxf",
        "--hidden-import",
        "scan_title",
        "--hidden-import",
        "pyperclip",
        "--hidden-import",
        "cv2",
        "--hidden-import",
        "numpy",
        str(launcher_path),
    ]
    print("[BUILD] Packaging Python backend + RapidOCR + UI + LMB template...")
    res = subprocess.run(cmd, cwd=str(root))
    if res.returncode != 0:
        print("[ERROR] PyInstaller failed. Install it first: py -3.11 -m pip install pyinstaller")
        return res.returncode

    dist_app = root / "dist" / APP_NAME
    shutil.copy2(template_dxf, dist_app / "template_lmb.dxf")

    download_portable_ollama(root / "_build_cache", dist_app / "ollama")

    if slim:
        (dist_app / "models").mkdir(exist_ok=True)
        print(f"[INFO] --slim build: '{chosen_model}' will auto-download once on first app launch.")
    else:
        assert src_root is not None and rel_manifest is not None
        copy_ollama_model(chosen_model, src_root, rel_manifest, dist_app / "models")

    iss_path = write_inno_setup_script(root, dist_app, slim=slim)
    iscc = find_iscc()
    if iscc:
        print(f"[INSTALLER] Compiling Windows installer with {iscc}...")
        inst_res = subprocess.run([str(iscc), str(iss_path)], cwd=str(root))
        if inst_res.returncode == 0:
            print(f"\n[DONE] One-click Windows installer ready in: {root / 'installer_output'}")
            return 0
        print("[WARN] Inno Setup compilation returned non-zero; check output above.")
    else:
        print("\n[DONE] Self-contained All-in-One folder ready:")
        print(f"       {dist_app}")
        print("       To compile into a one-click Setup.exe, install Inno Setup 6:")
        print("       winget install JRSoftware.InnoSetup")
        print(f"       Then run: ISCC.exe {iss_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())