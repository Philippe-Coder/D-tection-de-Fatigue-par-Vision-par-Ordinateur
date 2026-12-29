"""Ligne de commande : `fatigue-guard [gui|run|stats|train|profiles|doctor|quit|selftest]`."""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

from . import __version__
from .config import DEFAULT_PORT, DEFAULT_PROFILE, PROFILES


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-p", "--profile", choices=list(PROFILES), default=None,
                        help="profil d'utilisation (défaut : celui des réglages, "
                             f"sinon {DEFAULT_PROFILE})")
    parser.add_argument("-c", "--camera", type=int, default=None,
                        help="numéro de la caméra (défaut : celle des réglages)")
    parser.add_argument("--no-sound", action="store_true", help="désactive les alertes sonores")
    parser.add_argument("--no-cnn", action="store_true",
                        help="n'utilise pas le CNN des yeux, même s'il est entraîné")
    parser.add_argument("--no-phone", action="store_true",
                        help="ne cherche pas de téléphone dans l'image")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help="port du serveur d'état local pour les extensions")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fatigue-guard",
        description="Détection de fatigue et de distraction par webcam, 100 %% locale.")
    parser.add_argument("--version", action="version", version=f"fatigue-guard {__version__}")
    sub = parser.add_subparsers(dest="command")

    gui = sub.add_parser("gui", help="tableau de bord graphique (par défaut)")
    _common(gui)
    gui.add_argument("--start", action="store_true", help="démarre la surveillance tout de suite")
    gui.add_argument("--minimized", action="store_true",
                     help="démarre la surveillance, réduit dans la zone de notification")
    gui.add_argument("--tray", action="store_true",
                     help="attend dans la zone de notification, sans démarrer la surveillance")

    run = sub.add_parser("run", help="surveillance dans le terminal, sans fenêtre")
    _common(run)

    stats = sub.add_parser("stats", help="historique des dernières sessions")
    stats.add_argument("-n", type=int, default=15, help="nombre de sessions")

    train = sub.add_parser("train", help="entraîne le CNN d'état des yeux")
    train.add_argument("--data", default="data", help="dossier des données")
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--limit", type=int, default=0,
                       help="limite le nombre d'images (essai rapide)")

    evaluate = sub.add_parser(
        "evaluate", help="test guidé : mesure la détection posture par posture (2 min)")
    evaluate.add_argument("-p", "--profile", choices=list(PROFILES), default="etude")
    evaluate.add_argument("-c", "--camera", type=int, default=0)
    evaluate.add_argument("--no-cnn", action="store_true")
    evaluate.add_argument("--replay", metavar="CSV",
                          help="rejoue un enregistrement dans le code actuel, sans caméra")
    evaluate.add_argument("--collect-eyes", action="store_true",
                          help="garde de petites images de vos yeux (sur ce PC) pour apprendre "
                               "votre modèle des yeux personnel")

    eyes_ = sub.add_parser("eyes", help="modèle des yeux personnel (images collectées, "
                                        "entraînement, effacement)")
    eyes_.add_argument("action", choices=["status", "train", "delete"], nargs="?",
                       default="status")
    eyes_.add_argument("-y", "--yes", action="store_true", help="efface sans confirmation")

    auto = sub.add_parser("autostart", help="démarrage automatique avec Windows")
    auto.add_argument("action", choices=["on", "off", "status"], nargs="?", default="status")
    auto.add_argument("-p", "--profile", choices=list(PROFILES), default=DEFAULT_PROFILE)
    auto.add_argument("--no-monitoring", action="store_true",
                      help="lance l'application sans démarrer la surveillance (caméra éteinte)")

    learn = sub.add_parser("learn", help="ce que Fatigue Guard a appris de vos retours")
    learn.add_argument("action", choices=["status", "reset"], nargs="?", default="status")
    learn.add_argument("-y", "--yes", action="store_true", help="oublie sans confirmation")

    sub.add_parser("profiles", help="liste les profils disponibles")
    doctor =sub.add_parser("doctor", help="vérifie la caméra et les modèles")
    doctor.add_argument("-c", "--camera", type=int, default=0)

    quit_ = sub.add_parser("quit", help="ferme l'application si elle est ouverte")
    quit_.add_argument("--port", type=int, default=DEFAULT_PORT)
    quit_.add_argument("--timeout", type=float, default=8.0,
                       help="attente maximale de la fermeture, en secondes")

    sub.add_parser("selftest", help="vérifie l'installation sans caméra (modèles, détection)")
    return parser


# ------------------------------------------------------------------ commandes
def cmd_run(args) -> int:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text

    from .engine import Engine
    from .server import StatusServer

    console = Console()
    styles = {"ATTENTIF": "green", "DISTRAIT": "yellow", "FATIGUE": "yellow",
              "SOMNOLENT": "bold red", "ABSENT": "dim", "CALIBRATION": "cyan"}
    level_styles = {"info": "cyan", "warn": "yellow", "alarm": "bold red"}
    log: list[Text] = []
    errors: list[str] = []
    status = {"msg": "Démarrage…"}

    def on_update(_frame, snap, _face):
        for a in snap.alerts:
            line = Text(datetime.now().strftime("%H:%M:%S  "), style="dim")
            line.append(a.message, style=level_styles.get(a.level, ""))
            log.insert(0, line)
            del log[8:]

    from .settings import load as load_settings

    saved = load_settings()
    engine = Engine(args.profile or saved.profile,
                    saved.camera if args.camera is None else args.camera,
                    sound_enabled=saved.sound and not args.no_sound,
                    use_cnn=not args.no_cnn,
                    use_phone=saved.detect_phone and not args.no_phone,
                    on_update=on_update, on_error=errors.append,
                    on_status=lambda m: status.update(msg=m))
    engine.volume = saved.volume
    engine.use_portrait = saved.learn_portrait
    if saved.learn_feedback:
        from .learning.tuning import all_tunings

        engine.set_tunings(all_tunings())   # ce qui a été appris dans l'application
    server = StatusServer(engine.status, args.port)
    server.start()

    def render():
        s = engine.latest
        if not engine.running:
            return Panel(Text(status["msg"] or "Démarrage…", style="cyan"), title="Fatigue Guard")
        if engine.camera_state != "ok":
            # Caméra perdue ou masquée : surveillance interrompue, pas de chiffres périmés.
            return Panel(Text(engine.camera_message, style="bold red"),
                         title=f"Fatigue Guard · {engine.profile.label}", border_style="red",
                         subtitle="Ctrl+C pour arrêter")
        style = styles.get(s.state, "")
        color = "green" if s.vigilance >= 70 else "yellow" if s.vigilance >= 40 else "red"
        head = Table.grid(padding=(0, 2))
        head.add_row(Text(s.state_label.upper(), style=style),
                     ProgressBar(total=100, completed=s.vigilance, width=30,
                                 complete_style=color, finished_style=color),
                     Text(f"{s.vigilance:3.0f} %", style=f"bold {color}"))
        if s.state == "CALIBRATION":
            detail = f"Regardez l'écran normalement… {s.calibration * 100:.0f} %"
        else:
            detail = s.reason or "Tout va bien"
        grid = Table.grid(padding=(0, 3))
        grid.add_row("Yeux fermés", f"{s.perclos * 100:.0f} %", "Clignements",
                     f"{s.blink_rate:.0f}/min", "Bâillements", str(s.yawns))
        grid.add_row("Tête", f"{s.yaw:+.0f}° / {s.pitch:+.0f}°", "Distance",
                     f"{s.distance_cm:.0f} cm" if s.distance_cm else "—",
                     "Session", f"{int(s.session_s) // 60} min {int(s.session_s) % 60:02d}")
        alerts = Group(*log) if log else Text("Aucune alerte", style="dim")
        body = Group(head, Text(detail, style="dim"), Text(""), grid, Text(""),
                     Text("Alertes", style="bold"), alerts)
        return Panel(body, title=f"Fatigue Guard · {engine.profile.label}",
                     subtitle=f"{engine.fps:.0f} images/s · Ctrl+C pour arrêter", border_style=style)

    engine.start()
    try:
        with Live(render(), console=console, refresh_per_second=8, screen=False) as live:
            while not errors:
                time.sleep(0.12)
                live.update(render())
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        server.stop()
    if errors:
        console.print(f"[bold red]Erreur :[/] {errors[0]}")
        return 1
    console.print("Session terminée. Historique : [bold]fatigue-guard stats[/]")
    return 0


def cmd_stats(args) -> int:
    from rich.console import Console
    from rich.table import Table

    from .storage import recent_sessions

    sessions = recent_sessions(args.n)
    console = Console()
    if not sessions:
        console.print("Aucune session enregistrée pour l'instant.")
        return 0
    table = Table(title="Dernières sessions")
    for col in ("Date", "Profil", "Durée", "Vigilance moy.", "Min.", "Distrait",
                "Bâillements", "Alarmes"):
        table.add_column(col, justify="right" if col not in ("Date", "Profil") else "left")
    for s in sessions:
        profile = PROFILES.get(s["profile"])
        table.add_row(
            datetime.fromtimestamp(s["started"]).strftime("%d/%m/%Y %H:%M"),
            profile.label if profile else s["profile"],
            f"{int(s['duration_s']) // 60} min",
            f"{s['avg_vigilance']:.0f} %", f"{s['min_vigilance']:.0f} %",
            f"{int(s['distracted_s'])} s", str(s["yawns"]), str(s["alarms"]))
    console.print(table)
    return 0


def cmd_profiles(_args) -> int:
    for p in PROFILES.values():
        print(f"{p.key:<10} {p.label:<24} {p.description}")
    return 0


def cmd_doctor(args) -> int:
    import cv2

    from .detector import FaceDetector
    from .engine import open_camera
    from .eye_cnn import find_model

    ok = True
    print(f"fatigue-guard {__version__} · Python {sys.version.split()[0]} · OpenCV {cv2.__version__}")
    try:
        detector = FaceDetector(progress=print)
        print("[OK] Modèle de visage chargé")
    except Exception as exc:
        print(f"[ERREUR] Modèle de visage : {exc}")
        return 1
    cnn = find_model()
    print(f"[OK] CNN des yeux : {cnn}" if cnn else
          "[--] CNN des yeux non entraîné (facultatif : fatigue-guard train)")
    cap = open_camera(args.camera)
    if cap is None:
        print(f"[ERREUR] Caméra {args.camera} inaccessible")
        ok = False
    else:
        found = 0
        t0 = time.monotonic()
        frames = 0
        while time.monotonic() - t0 < 3.0:
            good, frame = cap.read()
            if not good:
                continue
            frames += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if detector.detect(rgb, int((time.monotonic() - t0) * 1000)):
                found += 1
        cap.release()
        h, w = frame.shape[:2] if frames else (0, 0)
        print(f"[OK] Caméra {args.camera} : {w}x{h}, {frames / 3.0:.0f} images/s analysées")
        print(f"[{'OK' if found else '--'}] Visage détecté sur {found}/{frames} images")
    detector.close()
    return 0 if ok else 1


def cmd_quit(args) -> int:
    """Demande à l'instance ouverte de se fermer (utilisé aussi par l'installateur)."""
    import json
    import urllib.request

    base = f"http://127.0.0.1:{args.port}"

    def running() -> bool:
        try:
            with urllib.request.urlopen(f"{base}/status", timeout=1.0) as resp:
                return json.load(resp).get("app") == "fatigue-guard"
        except Exception:
            return False

    if not running():
        print("Fatigue Guard n'est pas ouvert.")
        return 0
    request = urllib.request.Request(f"{base}/quit", data=b"", method="POST",
                                     headers={"X-Fatigue-Guard": "1"})
    try:
        urllib.request.urlopen(request, timeout=2.0).close()
    except Exception as exc:
        print(f"Impossible de fermer Fatigue Guard : {exc}")
        return 1
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if not running():
            print("Fatigue Guard est fermé.")
            return 0
        time.sleep(0.2)
    print("Fatigue Guard ne s'est pas fermé à temps.")
    return 1


def cmd_selftest(args) -> int:
    """Contrôle de l'installation sans caméra : modèles, MediaPipe, CNN, Qt."""
    import numpy as np

    failures = 0

    def check(name: str, func) -> None:
        nonlocal failures
        try:
            detail = func()
            print(f"[OK] {name}" + (f" : {detail}" if detail else ""))
        except Exception as exc:
            failures += 1
            print(f"[ERREUR] {name} : {exc}")

    def face_model():
        from .detector import FaceDetector, ensure_face_model

        path = ensure_face_model()
        detector = FaceDetector()
        try:
            frame = np.full((480, 640, 3), 128, np.uint8)  # image synthétique
            detector.detect(frame, 0)
        finally:
            detector.close()
        return str(path)

    def eye_cnn():
        from .eye_cnn import EyeStateCNN, find_model

        path = find_model()
        if path is None:
            return "absent (facultatif)"
        cnn = EyeStateCNN.load()
        if cnn is None:
            raise RuntimeError(f"chargement impossible : {path}")
        import numpy as np

        logits, feats = cnn.infer(np.zeros((2, 1, 32, 32), np.float32))
        if logits.shape != (2, 2) or feats is None or feats.shape != (2, 128):
            raise RuntimeError("sorties du modèle inattendues (logits, caractéristiques)")
        return f"{path}{' · modèle personnel adopté' if cnn.personal else ''}"

    def phone_model():
        from .objects import PhoneDetector, ensure_phone_model

        path = ensure_phone_model()
        detector = PhoneDetector()
        try:
            detector.detect(np.full((480, 640, 3), 128, np.uint8))
        finally:
            detector.close()
        return str(path)

    def hand_model():
        from .objects import HandDetector, ensure_hand_model

        path = ensure_hand_model()
        detector = HandDetector()
        try:
            face = np.zeros((478, 3))
            face[:, :2] = 0.5
            face[234, 0], face[454, 0] = 0.3, 0.7     # visage synthétique de 256 px
            detector.covers_mouth(np.full((480, 640, 3), 128, np.uint8), face)
        finally:
            detector.close()
        return str(path)

    def people_model():
        from .people import FaceSearch, ensure_detector_model

        path = ensure_detector_model()
        search = FaceSearch()
        try:
            search.find(np.full((720, 1280, 3), 128, np.uint8))   # 6 tuiles, sans visage
        finally:
            search.close()
        return str(path)

    def qt():
        from PySide6 import QtWidgets
        from PySide6 import __version__ as pyside

        # Charge le module graphique de Windows sans rien afficher.
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["fatigue-guard"])
        return f"PySide6 {pyside}, plateforme {app.platformName()}"

    print(f"fatigue-guard {__version__} · Python {sys.version.split()[0]}"
          + (" · version installée" if getattr(sys, "frozen", False) else ""))
    check("Modèle de visage", face_model)
    check("CNN des yeux", eye_cnn)
    check("Détection du téléphone", phone_model)
    check("Détection des mains", hand_model)
    check("Plusieurs visages", people_model)
    check("Interface", qt)
    print("Tout est en ordre." if not failures else f"{failures} problème(s) détecté(s).")
    return 0 if not failures else 1


def cmd_autostart(args) -> int:
    from . import autostart

    if not autostart.supported():
        print("Le démarrage automatique n'est disponible que sous Windows.")
        return 1
    if args.action == "on":
        command = autostart.enable(args.profile, monitoring=not args.no_monitoring)
        mode = ("en attente dans la zone de notification, caméra éteinte" if args.no_monitoring
                else "surveillance active dès l'ouverture de session")
        print(f"Démarrage automatique activé ({mode}).\n  {command}")
    elif args.action == "off":
        removed = autostart.disable()
        print("Démarrage automatique désactivé." if removed
              else "Le démarrage automatique n'était pas activé.")
    else:
        command = autostart.current()
        print(f"Activé :\n  {command}" if command else "Désactivé.")
    return 0


def cmd_learn(args) -> int:
    from . import storage
    from .learning.feedback import MIN_FEEDBACK
    from .learning.tuning import describe, describe_portraits
    from .settings import load as load_settings

    if args.action == "reset":
        if not args.yes:
            try:
                answer = input("Oublier vos retours, ressentis et repères personnels ? [o/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("o", "oui", "y", "yes"):
                print("Rien n'a été effacé.")
                return 1
        storage.clear_learning()
        print("Tout est oublié : Fatigue Guard revient aux réglages d'usine.")
        return 0

    saved = load_settings()
    if not saved.learn_feedback:
        print("Apprentissage par vos retours désactivé dans les réglages : rien n'est appliqué.")
    if not saved.learn_portrait:
        print("Repères personnels désactivés dans les réglages : rien n'est appliqué.")
    lines = describe() + describe_portraits()
    if not lines:
        print("Rien d'appris pour l'instant. Répondez « Fausse alerte » ou « C'était juste » "
              "sous les alertes de l'application ; vos repères se construisent au fil des "
              "sessions.")
        return 0
    for line in lines:
        print(f"• {line}")
    print(f"\nUn réglage bouge à partir de {MIN_FEEDBACK} retours. Conduite et examen ne changent "
          "jamais ; les alarmes d'endormissement ne sont jamais assouplies.")
    return 0


def cmd_eyes(args) -> int:
    from rich.console import Console

    from .evaluation import print_eye_report
    from .eye_cnn import EyeStateCNN
    from .learning import eyes

    console = Console()
    if args.action == "delete":
        if not args.yes:
            try:
                answer = input(f"Effacer vos images d'yeux et le modèle personnel "
                               f"({eyes.PERSONAL_DIR}) ? [o/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("o", "oui", "y", "yes"):
                print("Rien n'a été effacé.")
                return 1
        eyes.delete_all()
        print("Images d'yeux et modèle personnel effacés : le modèle général est utilisé.")
        return 0
    if args.action == "train":
        cnn = EyeStateCNN.load(personal=False)
        if cnn is None or not cnn.has_features:
            print("Le CNN des yeux est absent ou trop ancien : impossible d'apprendre.")
            return 1
        report = eyes.train(cnn)
        print_eye_report(console, report)
        return 0 if report["status"] in ("adopted", "kept_general") else 1

    s = eyes.status()
    if not s["sessions"]:
        print("Aucune image d'yeux collectée. Pour apprendre votre modèle des yeux, lancez :\n"
              "  fatigue-guard evaluate --collect-eyes")
        return 0
    print(f"Images : {s['open']} yeux ouverts, {s['closed']} yeux fermés, "
          f"{s['sessions']} collecte(s), dans {eyes.PERSONAL_DIR}")
    for line in eyes.describe():
        print(f"• {line}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "gui"
    if command == "gui":
        from .gui import run_gui

        return run_gui(
            profile=getattr(args, "profile", None),
            camera=getattr(args, "camera", None),
            sound=False if getattr(args, "no_sound", False) else None,
            port=getattr(args, "port", DEFAULT_PORT),
            autostart=getattr(args, "start", False),
            minimized=getattr(args, "minimized", False),
            tray=getattr(args, "tray", False),
            use_cnn=not getattr(args, "no_cnn", False),
            use_phone=not getattr(args, "no_phone", False),
        )
    if command == "run":
        return cmd_run(args)
    if command == "stats":
        return cmd_stats(args)
    if command == "profiles":
        return cmd_profiles(args)
    if command == "doctor":
        return cmd_doctor(args)
    if command == "autostart":
        return cmd_autostart(args)
    if command == "quit":
        return cmd_quit(args)
    if command == "selftest":
        return cmd_selftest(args)
    if command == "learn":
        return cmd_learn(args)
    if command == "evaluate":
        from .evaluation import replay, run

        if args.replay:
            return replay(args.replay, args.profile)
        if args.collect_eyes and args.no_cnn:
            print("--collect-eyes a besoin du CNN des yeux : retirez --no-cnn.")
            return 2
        return run(args.profile, args.camera, use_cnn=not args.no_cnn,
                   collect_eyes=args.collect_eyes)
    if command == "eyes":
        return cmd_eyes(args)
    if command == "train":
        from .training import train

        return train(args.data, epochs=args.epochs, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
