"""Point d'entrée des exécutables Windows (PyInstaller).

`FatigueGuard.exe` n'a pas de console : sys.stdout et sys.stderr valent None.
Les messages sont alors écrits dans ~/.fatigue_guard/logs/app.log, ce qui
évite les plantages sur print() et garde une trace en cas de problème.
"""
from __future__ import annotations

import multiprocessing
import sys


def _redirect_output() -> None:
    if sys.stdout is not None and sys.stderr is not None:
        return
    from fatigue_guard.config import LOG_DIR

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = LOG_DIR / "app.log"
        if log.exists() and log.stat().st_size > 1_000_000:
            log.replace(log.with_suffix(".old.log"))
        stream = open(log, "a", encoding="utf-8", buffering=1, errors="replace")
    except OSError:
        import os

        stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


def main() -> int:
    multiprocessing.freeze_support()
    _redirect_output()
    from fatigue_guard.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
