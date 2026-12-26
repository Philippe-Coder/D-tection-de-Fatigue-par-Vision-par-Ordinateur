"""Archive de l'extension navigateur : dist/fatigue-guard-browser-<version>.zip.

La version est lue dans browser-extension/manifest.json. Les chemins de
l'archive utilisent des barres obliques, comme l'exigent Chrome et Edge.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "browser-extension"


def build(out_dir: Path = ROOT / "dist") -> Path:
    version = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))["version"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"fatigue-guard-browser-{version}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(SOURCE.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(SOURCE).as_posix())
    return out


if __name__ == "__main__":
    target = build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist")
    print(target)
