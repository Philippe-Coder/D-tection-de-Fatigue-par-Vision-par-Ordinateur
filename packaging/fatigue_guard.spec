# -*- mode: python ; coding: utf-8 -*-
"""Construction de la version Windows (PyInstaller, mode dossier).

    pyinstaller packaging/fatigue_guard.spec --noconfirm

Deux exécutables partagent les mêmes bibliothèques (dist/FatigueGuard/) :
  - FatigueGuard.exe   application graphique, sans console
  - fatigue-guard.exe  ligne de commande (run, stats, doctor, quit, selftest…)
Les modèles (visage + CNN des yeux) sont livrés : aucun téléchargement au
premier lancement.
"""
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct,
    VSVersionInfo,
)

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))

from fatigue_guard import __version__  # noqa: E402
from fatigue_guard.detector import ensure_face_model  # noqa: E402
from fatigue_guard.objects import ensure_hand_model, ensure_phone_model  # noqa: E402
from fatigue_guard.people import ensure_detector_model  # noqa: E402

ASSETS = ROOT / "build" / "assets"
ICON = ASSETS / "fatigue_guard.ico"
if not ICON.exists():
    raise SystemExit("Icône absente : lancez d'abord packaging/make_assets.py")

datas = [(str(ensure_face_model(print)), "models"),
         (str(ensure_phone_model(print)), "models"),
         (str(ensure_hand_model(print)), "models"),
         (str(ensure_detector_model(print)), "models")]
cnn = ROOT / "models" / "eye_state.onnx"
if cnn.exists():
    datas.append((str(cnn), "models"))
else:
    print("Attention : CNN des yeux absent, la version installée utilisera l'EAR seul.")

# MediaPipe 1.x charge sa bibliothèque native par ctypes : le hook standard ne
# la voit pas, on la déclare explicitement en gardant son chemin relatif.
binaries = collect_dynamic_libs("mediapipe")
if not any("libmediapipe" in src for src, _ in binaries):
    raise SystemExit("libmediapipe.dll introuvable : vérifiez l'installation de mediapipe")

EXCLUDES = [
    # Entraînement et outils de développement : inutiles à l'exécution.
    "torch", "torchvision", "onnx", "fatigue_guard.training",
    "matplotlib", "scipy", "pandas", "IPython", "jupyter", "pytest", "tkinter",
    "sounddevice", "PIL",
    # Modules Qt non utilisés (l'interface n'utilise que QtCore/QtGui/QtWidgets).
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets",
    "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.Qt3DCore", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtMultimedia", "PySide6.QtNetwork",
    "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets", "PySide6.QtSql", "PySide6.QtTest",
    "PySide6.QtBluetooth", "PySide6.QtPositioning", "PySide6.QtSerialPort",
    "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtSvgWidgets",
]

nums = tuple(int(x) for x in __version__.split(".")) + (0,)
VERSION = VSVersionInfo(
    ffi=FixedFileInfo(filevers=nums, prodvers=nums),
    kids=[
        StringFileInfo([StringTable("040C04B0", [
            StringStruct("CompanyName", "Philippe-Coder"),
            StringStruct("FileDescription", "Fatigue Guard"),
            StringStruct("FileVersion", __version__),
            StringStruct("InternalName", "FatigueGuard"),
            StringStruct("LegalCopyright", "Licence MIT"),
            StringStruct("OriginalFilename", "FatigueGuard.exe"),
            StringStruct("ProductName", "Fatigue Guard"),
            StringStruct("ProductVersion", __version__),
        ])]),
        VarFileInfo([VarStruct("Translation", [0x040C, 1200])]),
    ],
)

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=["fatigue_guard.cli", "fatigue_guard.ui.window"],
    excludes=EXCLUDES,
    runtime_hooks=[str(ROOT / "packaging" / "rthook_matplotlib.py")],
    noarchive=False,
    optimize=1,
)

# Binaires inutiles entraînés par les hooks (~90 Mo) :
#  - décodeur vidéo ffmpeg d'OpenCV : la caméra passe par MSMF/DirectShow ;
#  - OpenGL logiciel, Qt Quick/QML/PDF/réseau, clavier virtuel, tactile.
DROP = (
    "opencv_videoio_ffmpeg", "opengl32sw", "qt6quick", "qt6qml", "qt6pdf",
    "qt6network", "qt6opengl", "qt6virtualkeyboard", "qpdf.dll",
    "qtvirtualkeyboardplugin", "qtuiotouchplugin",
)


def keep(entry):
    name = Path(entry[0]).name.lower()
    return not any(name.startswith(d) or name == d for d in DROP)


a.binaries = [b for b in a.binaries if keep(b)]
a.datas = [d for d in a.datas if keep(d)]
pyz = PYZ(a.pure)


def executable(name, console):
    return EXE(
        pyz, a.scripts, [],
        exclude_binaries=True,
        name=name,
        console=console,
        icon=str(ICON),
        version=VERSION,
        upx=False,                # UPX déclenche des faux positifs antivirus
        disable_windowed_traceback=False,
    )


gui = executable("FatigueGuard", console=False)
cli = executable("fatigue-guard", console=True)

coll = COLLECT(
    gui, cli,
    a.binaries, a.datas,
    upx=False,
    name="FatigueGuard",
)
