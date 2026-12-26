"""Outils de publication, utilisés par la construction automatique (GitHub Actions).

    python packaging/release.py version
        Affiche la version du code (fatigue_guard/__init__.py).

    python packaging/release.py check v1.5.0
        Vérifie que le tag, les quatre fichiers de version et les notes de
        version concordent. Échoue sinon : une release mal numérotée ne part pas.

    python packaging/release.py notes <sha256> <fichier de sortie>
        Assemble les notes : packaging/release-notes/v<version>.md, puis le
        tableau des téléchargements et l'empreinte de l'installateur.
"""
from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = ROOT / "packaging" / "release-notes"


def versions() -> dict[str, str]:
    init = (ROOT / "fatigue_guard" / "__init__.py").read_text(encoding="utf-8")
    return {
        "fatigue_guard/__init__.py": re.search(r'__version__\s*=\s*"([^"]+)"', init).group(1),
        "pyproject.toml": tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        ["project"]["version"],
        "vscode-extension/package.json": json.loads(
            (ROOT / "vscode-extension" / "package.json").read_text(encoding="utf-8"))["version"],
        "browser-extension/manifest.json": json.loads(
            (ROOT / "browser-extension" / "manifest.json").read_text(encoding="utf-8"))["version"],
    }


def check(tag: str) -> list[str]:
    """Problèmes empêchant la publication (liste vide = tout concorde)."""
    found = versions()
    problems = [f"{name} : {v}" for name, v in found.items() if f"v{v}" != tag]
    if problems:
        problems.insert(0, f"Le tag {tag} ne correspond pas à la version de :")
    version = tag.removeprefix("v")
    if not (NOTES_DIR / f"v{version}.md").exists():
        problems.append(f"Notes de version absentes : packaging/release-notes/v{version}.md")
    return problems


def notes(sha256: str) -> str:
    version = versions()["fatigue_guard/__init__.py"]
    body = (NOTES_DIR / f"v{version}.md").read_text(encoding="utf-8").rstrip()
    return f"""{body}

## Téléchargements

| Fichier | Usage |
|---|---|
| `FatigueGuard-Setup-{version}.exe` | Installateur Windows (recommandé). Aucun prérequis. |
| `FatigueGuard-Setup-{version}.exe.sha256` | Empreinte SHA-256 de l'installateur. |
| `fatigue-guard-{version}.vsix` | Extension VS Code. |
| `fatigue-guard-browser-{version}.zip` | Extension Chrome / Edge (à charger décompressée). |

SHA-256 de l'installateur : `{sha256.upper()}`

Construit et testé automatiquement par GitHub Actions à partir du tag `v{version}`.

> L'installateur n'est pas signé : Windows SmartScreen peut afficher « Windows a protégé votre ordinateur ». Cliquez sur **Informations complémentaires → Exécuter quand même**.
"""


def main(argv: list[str]) -> int:
    if argv == ["version"]:
        print(versions()["fatigue_guard/__init__.py"])
        return 0
    if len(argv) == 2 and argv[0] == "check":
        problems = check(argv[1])
        for line in problems:
            print(line)
        if not problems:
            print(f"{argv[1]} : versions et notes en ordre.")
        return 1 if problems else 0
    if len(argv) == 3 and argv[0] == "notes":
        Path(argv[2]).write_text(notes(argv[1]), encoding="utf-8")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
