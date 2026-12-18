#!/usr/bin/env python3
"""RoadTwin-GAN Single-Command Application Runner.

Starts the Flask backend (which serves both the frontend website and REST APIs)
and automatically opens http://127.0.0.1:5000 in your web browser.
"""

from __future__ import annotations

import os
import sys
import time
import webbrowser
from pathlib import Path
import subprocess

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"

# Determine python executable (prefer backend/.venv, root .venv, or root venv if present)
if sys.platform == "win32":
    candidates = [
        BACKEND_DIR / ".venv" / "Scripts" / "python.exe",
        ROOT_DIR / ".venv" / "Scripts" / "python.exe",
        ROOT_DIR / "venv" / "Scripts" / "python.exe",
    ]
else:
    candidates = [
        BACKEND_DIR / ".venv" / "bin" / "python",
        ROOT_DIR / ".venv" / "bin" / "python",
        ROOT_DIR / "venv" / "bin" / "python",
    ]

venv_python = next((p for p in candidates if p.exists()), None)
PYTHON_EXE = str(venv_python) if venv_python is not None else sys.executable
APP_SCRIPT = str(BACKEND_DIR / "app.py")
PORT = os.getenv("PORT", "5000")
URL = f"http://127.0.0.1:{PORT}"


def main() -> None:
    print("=" * 64)
    print("  RoadTwin-GAN: Pavement Damage GAN Augmentation & Monitoring")
    print(f"  Launching Full-Stack Application on {URL} ...")
    print(f"  Python Interpreter: {PYTHON_EXE}")
    print("=" * 64)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND_DIR)

    # Delay opening the browser slightly until the server starts listening
    def open_browser():
        time.sleep(1.2)
        try:
            webbrowser.open(URL)
        except Exception:
            pass

    import threading
    threading.Thread(target=open_browser, daemon=True).start()

    # Run Flask app
    try:
        subprocess.run([PYTHON_EXE, APP_SCRIPT], cwd=str(BACKEND_DIR), env=env, check=True)
    except KeyboardInterrupt:
        print("\n[RoadTwin-GAN] Application stopped gracefully.")


if __name__ == "__main__":
    main()
