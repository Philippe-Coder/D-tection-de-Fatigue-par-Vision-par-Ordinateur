"""Génère les images de l'installateur à partir du logo dessiné par l'application.

    python packaging/make_assets.py

Produit dans build/assets/ :
  - fatigue_guard.ico        icône multi-tailles (16 → 256 px)
  - wizard_small_*.png       petit logo de l'assistant d'installation
  - wizard_large_*.bmp       bandeau de la page d'accueil de l'assistant
Ainsi l'icône reste identique à celle de la barre des tâches, sans fichier
binaire à maintenir dans le dépôt.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from fatigue_guard.ui.theme import ACCENT, BG, MUTED, PALETTES, TEXT, make_icon  # noqa: E402

OUT = ROOT / "build" / "assets"
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
SMALL_SIZES = (55, 83, 110, 138)             # 100 %, 150 %, 200 %, 250 %
LARGE_SIZES = ((164, 314), (246, 471), (328, 628))
DARK = PALETTES["sombre"]
_APP = None


def png_bytes(image: QtGui.QImage) -> bytes:
    data = QtCore.QByteArray()
    buf = QtCore.QBuffer(data)
    buf.open(QtCore.QIODevice.WriteOnly)
    image.save(buf, "PNG")
    buf.close()
    return bytes(data)


def logo(size: int) -> QtGui.QImage:
    return make_icon(ACCENT, size).pixmap(size, size).toImage()


def dib_bytes(image: QtGui.QImage) -> bytes:
    """Entrée ICO classique : BGRA 32 bits de bas en haut + masque AND.

    Toutes les API Windows la lisent, contrairement au PNG réservé au 256 px.
    """
    img = image.convertToFormat(QtGui.QImage.Format_ARGB32)  # BGRA en mémoire
    w, h = img.width(), img.height()
    header = struct.pack("<IiiHHIIiiII", 40, w, h * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    rows = [bytes(img.constScanLine(y))[: w * 4] for y in range(h)]
    pixels = b"".join(reversed(rows))
    mask_row = ((w + 31) // 32) * 4
    return header + pixels + b"\x00" * (mask_row * h)


def write_ico(path: Path) -> None:
    images = [png_bytes(logo(s)) if s >= 256 else dib_bytes(logo(s)) for s in ICO_SIZES]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries, blobs = b"", b""
    for size, blob in zip(ICO_SIZES, images):
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(blob), offset)
        offset += len(blob)
        blobs += blob
    path.write_bytes(header + entries + blobs)


def save_bmp(image: QtGui.QImage, path: Path) -> None:
    # 24 bits sans transparence : le format le plus sûr pour Inno Setup.
    image.convertToFormat(QtGui.QImage.Format_RGB888).save(str(path), "BMP")


def save_small(size: int, path: Path) -> None:
    # PNG transparent : s'affiche proprement sur l'assistant clair comme sombre.
    logo(size).save(str(path), "PNG")


def large_image(w: int, h: int) -> QtGui.QImage:
    img = QtGui.QImage(w, h, QtGui.QImage.Format_RGB32)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.TextAntialiasing)
    grad = QtGui.QLinearGradient(0, 0, 0, h)
    grad.setColorAt(0, QtGui.QColor(DARK[BG]).lighter(135))
    grad.setColorAt(1, QtGui.QColor(DARK[BG]))
    p.fillRect(img.rect(), grad)
    k = w / 164.0
    icon = int(84 * k)
    p.drawImage(QtCore.QRect((w - icon) // 2, int(92 * k), icon, icon), logo(icon))
    font = QtGui.QFont("Segoe UI Variable Display")
    font.setPixelSize(int(19 * k))
    font.setWeight(QtGui.QFont.DemiBold)
    p.setFont(font)
    p.setPen(QtGui.QColor(DARK[TEXT]))
    p.drawText(QtCore.QRect(0, int(192 * k), w, int(28 * k)), Qt.AlignHCenter, "Fatigue Guard")
    font.setPixelSize(int(11 * k))
    font.setWeight(QtGui.QFont.Normal)
    p.setFont(font)
    p.setPen(QtGui.QColor(DARK[MUTED]))
    p.drawText(QtCore.QRect(int(12 * k), int(222 * k), w - int(24 * k), int(40 * k)),
               Qt.AlignHCenter | Qt.TextWordWrap, "Vigilance et attention,\n100 % locale")
    p.end()
    return img


def main() -> int:
    global _APP
    # Les polices et le dessin de texte exigent une application Qt vivante.
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    OUT.mkdir(parents=True, exist_ok=True)
    write_ico(OUT / "fatigue_guard.ico")
    for s in SMALL_SIZES:
        save_small(s, OUT / f"wizard_small_{s}.png")
    for w, h in LARGE_SIZES:
        save_bmp(large_image(w, h), OUT / f"wizard_large_{w}.bmp")
    print(f"Images générées dans {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
