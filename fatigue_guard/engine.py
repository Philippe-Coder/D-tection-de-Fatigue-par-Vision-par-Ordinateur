"""Moteur : caméra -> visage -> mesures -> analyse, dans un thread dédié."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import cv2
import numpy as np

from . import alerts as sound
from .analyzer import Alert, FatigueAnalyzer, Snapshot
from .config import Profile, get_profile
from .detector import Face, FaceDetector
from .eye_cnn import EyeStateCNN, eye_images
from .features import metrics_from_face
from .people import (DETECT_EVERY_S, LOST_S, CropLandmarker, FaceSearch, PeopleTracker,
                     box_from_landmarks)
from .quality import QualityMonitor, denoise
from . import storage
from .learning.portrait import Portrait, camera_key, merge
from .storage import SessionRecorder

UpdateCallback = Callable[[np.ndarray, Snapshot, "Face | None"], None]


def _load_phone(progress):
    from .objects import PhoneDetector
    return PhoneDetector(progress=progress)


def _load_hands(progress):
    from .objects import HandDetector
    return HandDetector(progress=progress)


def _phone_seen(detector, frame_rgb) -> bool:
    return bool(detector.detect(frame_rgb))


def _hand_on_mouth(detector, frame_rgb, landmarks) -> bool:
    return detector.covers_mouth(frame_rgb, landmarks)


# ------------------------------------------------------------------ caméra
# Une caméra peut disparaître en pleine session : débranchée, prise par une
# autre application (Teams, Zoom), PC sorti de veille, pilote qui fige l'image.
# La surveillance ne doit jamais s'arrêter en silence : on prévient, on tente
# de reconnecter sans fin, et l'on reprend dès que l'image revient.
CAMERA_FAIL_S = 2.0          # lectures en échec pendant 2 s : caméra perdue
FROZEN_S = 5.0               # image strictement identique 5 s : flux figé (un capteur a du bruit)
BLACK_S = 3.0                # image noire 3 s : cache de la caméra fermé ?
BLACK_LEVEL = 8              # niveau maximal (sur 255) d'une image « noire »
RECONNECT_DELAYS_S = (1.0, 2.0, 3.0, 5.0)   # puis toutes les 5 s
START_WAIT_S = 8.0           # au démarrage (session Windows), la caméra peut tarder
RECALIBRATE_AFTER_S = 60.0   # coupure plus longue : la personne a pu bouger
# Plusieurs personnes (people.py) : image plus grande, pour garder lisibles les
# visages lointains, et temps de calcul partagé entre les personnes.
SUPERVISION_SIZE = (1280, 720)
PEOPLE_FRAME_BUDGET_S = 0.09     # au plus ~90 ms de suivi par image (≥ 8 images/s)
PEOPLE_MAX_PER_FRAME = 6

CAMERA_MESSAGES = {
    "lost": "Caméra perdue : la surveillance est interrompue. Reconnexion en cours…",
    "frozen": "L'image de la caméra est figée : la surveillance est interrompue. "
              "Reconnexion en cours…",
    "blocked": "Image noire : le cache de la caméra est peut-être fermé. La surveillance "
               "ne voit plus votre visage.",
    "ok": "Caméra retrouvée : la surveillance a repris.",
}


class CameraWatch:
    """Repère une caméra perdue, figée ou masquée, à partir des images reçues."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._fail_since: float | None = None
        self._sig: bytes | None = None
        self._same_since: float | None = None
        self._black_since: float | None = None

    def read_failed(self, t: float) -> bool:
        """Lecture en échec ; vrai quand les échecs durent depuis CAMERA_FAIL_S."""
        if self._fail_since is None:
            self._fail_since = t
        return t - self._fail_since >= CAMERA_FAIL_S

    def frame(self, t: float, frame: np.ndarray) -> str | None:
        """Image reçue ; renvoie "blocked", "frozen" ou None si elle est normale."""
        self._fail_since = None
        small = cv2.resize(frame, (32, 24), interpolation=cv2.INTER_AREA)
        if int(small.max()) <= BLACK_LEVEL:
            self._black_since = t if self._black_since is None else self._black_since
            self._sig = None
            return "blocked" if t - self._black_since >= BLACK_S else None
        self._black_since = None
        sig = small.tobytes()
        if sig != self._sig:
            # Nouvelle image : le chronomètre « figée » part de sa première apparition.
            self._sig, self._same_since = sig, t
            return None
        return "frozen" if t - self._same_since >= FROZEN_S else None


def open_camera(index: int, size: tuple[int, int] = (640, 480)) -> cv2.VideoCapture | None:
    """Ouvre la caméra ; `size` est demandée, la caméra donne ce qu'elle peut."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


class _Watcher:
    """Lance un détecteur secondaire quelques fois par seconde, dans un fil à part.

    Téléphone et mains (~20-40 ms) ne doivent pas retarder l'analyse des yeux,
    qui suit chaque image. Le dernier résultat connu est réutilisé entre deux
    recherches. En cas d'échec (modèle introuvable hors ligne), la recherche
    est simplement désactivée pour la session.
    """

    def __init__(self, name: str, factory: Callable, check: Callable, every_s: float = 0.33):
        self._name = name
        self._factory = factory      # () -> détecteur
        self._check = check          # (détecteur, *args) -> bool
        self.every_s = every_s
        self._detector = None
        self._pool: ThreadPoolExecutor | None = None
        self._future = None
        self._next = 0.0
        self.seen: bool | None = None
        self.error = ""

    def ready(self) -> bool:
        if self._detector is None and not self.error:
            try:
                self._detector = self._factory()
                self._pool = ThreadPoolExecutor(1, thread_name_prefix=self._name)
            except Exception as exc:  # hors ligne, modèle corrompu…
                self.error = str(exc)
        return self._detector is not None

    def update(self, now: float, *args) -> bool | None:
        if self._future is not None and self._future.done():
            try:
                self.seen = bool(self._future.result())
            except Exception:
                self.seen = None
            self._future = None
        if self._future is None and now >= self._next:
            self._next = now + self.every_s
            self._future = self._pool.submit(self._check, self._detector, *args)
        return self.seen

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        if self._detector is not None:
            self._detector.close()


class Engine:
    """Boucle de capture et d'analyse.

    `on_update(frame_bgr, snapshot, face)` est appelé depuis le thread du
    moteur à chaque image ; `on_error(message)` en cas de panne ;
    `on_status(message)` pour les étapes de démarrage.
    """

    def __init__(self, profile: str | Profile = "bureau", camera: int = 0, *,
                 sound_enabled: bool = True, record: bool = True, use_cnn: bool = True,
                 use_phone: bool = True, use_hands: bool = True,
                 on_update: UpdateCallback | None = None,
                 on_error: Callable[[str], None] | None = None,
                 on_status: Callable[[str], None] | None = None,
                 on_camera: Callable[[str, str], None] | None = None):
        self.profile = profile if isinstance(profile, Profile) else get_profile(profile)
        self.camera = camera
        self.sound_enabled = sound_enabled
        self.volume = "normal"   # faible | normal | fort
        self.record = record
        self.use_cnn = use_cnn
        self.use_phone = use_phone     # modifiable en cours de route (réglages)
        self.phone_error = ""
        self.use_hands = use_hands     # main devant la bouche (bâillement caché)
        # Ajustements appris de vos retours, par profil (learning/tuning.py).
        self.tunings: dict[str, dict[str, float]] = {}
        # Portrait personnel par caméra (learning/portrait.py), lu et enrichi
        # à chaque session si l'option est active.
        self.use_portrait = True
        self.portrait_key: str | None = None
        self.cnn_personal = False      # modèle des yeux personnel adopté (niveau 3)
        # Collecte des yeux (test guidé avec --collect-eyes uniquement) :
        # on_eyes(t, images 32×32, avis MediaPipe) à chaque image avec visage.
        self.on_eyes: Callable[[float, list, float], None] | None = None
        self.last_session_id: int | None = None    # dernière session enregistrée
        self.last_session_s = 0.0                  # et sa durée
        self.on_update = on_update
        self.on_error = on_error
        self.on_status = on_status
        # État de la caméra : "ok", "lost" (perdue ou figée, reconnexion en cours)
        # ou "blocked" (image noire). on_camera(état, message) à chaque changement.
        self.on_camera = on_camera
        self.camera_state = "ok"
        self.camera_message = ""
        # Journal de diagnostic (diagnostics.py) : chiffres seulement, activable en cours de route.
        self.diagnostic = False
        self._diag = None
        # Mode : "personnel" (une personne, la plus proche) ou "supervision" (plusieurs
        # personnes suivies et analysées séparément). Pris en compte au démarrage.
        self.mode = "personnel"
        self.people = PeopleTracker()
        self.primary_id: int | None = None      # personne affichée en grand
        self._search = None
        self._last_search = -1e9
        self._face_cost_s = 0.035               # coût mesuré du suivi d'une personne

        self.latest = Snapshot(profile=self.profile.key)
        self.last_signals: dict = {}   # signaux bruts de la dernière image (diagnostic)
        self.analyzer: FatigueAnalyzer | None = None
        self.fps = 0.0
        self.quality = QualityMonitor()
        self.cnn_active = False
        self.running = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._recalibrate = threading.Event()
        self._new_profile: Profile | None = None
        self._lock = threading.Lock()
        self._recent_alerts: deque[dict] = deque(maxlen=20)
        self._alert_seq = 0

    # -------------------------------------------------------------- contrôle
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="fatigue-engine", daemon=True)
        self._thread.start()

    def stop(self, wait: bool = True) -> None:
        self._stop.set()
        if wait and self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    def set_profile(self, key: str) -> None:
        with self._lock:
            self._new_profile = get_profile(key)

    def recalibrate(self) -> None:
        self._recalibrate.set()

    def set_tunings(self, tunings: dict[str, dict[str, float]]) -> None:
        """Nouveaux ajustements appris ; pris en compte tout de suite."""
        self.tunings = tunings
        analyzer = self.analyzer
        if analyzer is not None:
            analyzer.tuning = dict(tunings.get(analyzer.profile.key, {}))

    def status(self) -> dict:
        """État pour le serveur local."""
        data = self.latest.to_dict()
        del data["alerts"]  # propres à une image ; les extensions lisent recent_alerts
        data["recent_alerts"] = list(self._recent_alerts)
        data["running"] = self.running
        data["fps"] = round(self.fps, 1)
        data["profile_label"] = self.profile.label
        issue = self.quality.issue if self.running else None
        data["quality"] = issue.code if issue else ""
        data["quality_message"] = f"{issue.title} : {issue.advice}" if issue else ""
        data["camera"] = self.camera_state if self.running else "ok"
        data["mode"] = self.mode
        if self.mode == "supervision" and self.running:
            data["people"] = self.people_status()
        if self.running and self.camera_state != "ok":
            # Ne jamais laisser croire que la surveillance continue : l'état
            # affiché par les extensions devient « Caméra perdue ».
            data.update(state="CAMERA", alarm=False, quality=self.camera_state,
                        state_label="Caméra masquée" if self.camera_state == "blocked"
                        else "Caméra perdue",
                        reason=self.camera_message, quality_message=self.camera_message)
        for key, value in list(data.items()):
            if isinstance(value, float):
                data[key] = round(value, 2)
        return data

    # ------------------------------------------------------ portrait personnel
    def _load_portrait(self, frame, mode: str) -> Portrait | None:
        h, w = frame.shape[:2]
        self.portrait_key = camera_key(self.camera, w, h, mode)
        if not self.use_portrait:
            return None
        return Portrait.from_dict(storage.get_portrait(self.portrait_key))

    def _learn_portrait(self, analyzer: FatigueAnalyzer | None) -> None:
        """Fin de session : les moments calmes rejoignent le portrait de cette caméra."""
        if analyzer is None or not self.use_portrait or self.portrait_key is None:
            return
        summary = analyzer.sampler.summary()
        if summary is None:
            return
        old = Portrait.from_dict(storage.get_portrait(self.portrait_key))
        storage.save_portrait(self.portrait_key, merge(old, summary).to_dict())

    # ------------------------------------------------------ plusieurs personnes
    def _people_step(self, now: float, rgb: np.ndarray, analysed: np.ndarray, t_start: float,
                     cnn) -> tuple[Snapshot, Face | None]:
        """Une image en mode supervision : recherche, suivi à tour de rôle, analyse par personne."""
        h, w = rgb.shape[:2]
        tracker = self.people
        if self._search is None:
            self._say("Chargement de la détection des visages…")
            self._search = FaceSearch(progress=self._say)
            self._say("")
        with self._lock:
            if now - self._last_search >= DETECT_EVERY_S or not tracker.visible(now):
                self._last_search = now
                for k in tracker.update(now, self._search.find(rgb)):
                    k.analyzer = FatigueAnalyzer(self.profile, self.tunings.get(self.profile.key))
                    k.landmarker = CropLandmarker()
            if self.primary_id not in tracker.tracks:
                visible = tracker.visible(now)
                self.primary_id = max(visible, key=lambda k: k.box.w).id if visible else None
            budget = int(min(PEOPLE_MAX_PER_FRAME,
                             max(1, PEOPLE_FRAME_BUDGET_S // max(self._face_cost_s, 1e-3))))
            due = tracker.due(now, budget, self.primary_id)
        n_visible = len(tracker.visible(now))
        alerts = []
        for k in due:
            t0 = time.perf_counter()
            face = k.landmarker.detect(rgb, k.box, int((now - t_start) * 1000))
            metrics = None
            if face is not None:
                tracker.follow(k, now, box_from_landmarks(face.landmarks, w, h))
                metrics = metrics_from_face(face.landmarks, face.blendshapes, face.matrix, w / h)
                if cnn is not None:
                    images = eye_images(analysed, face.landmarks)
                    if images:
                        p_closed = float(cnn.closed_probabilities(images).mean())
                        metrics.eye_closed = 0.5 * metrics.eye_closed + 0.5 * p_closed
                # Visage lointain : yeux moins lisibles, renfort par la tête (mesuré).
                metrics.eyes_degraded = k.tier != "complete" or self.quality.degraded
            k.face = face
            k.snapshot = k.analyzer.update(now, metrics, n_visible, None)
            k.last_update = now
            for a in k.snapshot.alerts:
                a.message = f"{k.name} — {a.message}"
                a.data = {**a.data, "person": k.id}
                alerts.append(a)
            cost = time.perf_counter() - t0
            self._face_cost_s = 0.9 * self._face_cost_s + 0.1 * cost
        primary = tracker.tracks.get(self.primary_id) if self.primary_id is not None else None
        if primary is not None and primary.snapshot is not None:
            self.analyzer = primary.analyzer
            snap = replace(primary.snapshot, alerts=alerts)
            return snap, primary.face
        return Snapshot(profile=self.profile.key, alerts=alerts, n_faces=n_visible), None

    def people_status(self) -> list[dict]:
        """État de chaque personne suivie, pour l'interface et les extensions."""
        out = []
        now = time.monotonic()
        for k in sorted(self.people.tracks.values(), key=lambda k: k.id):
            s = k.snapshot
            out.append({
                "id": k.id, "name": k.name, "enabled": k.enabled,
                "primary": k.id == self.primary_id,
                "present": k.lost_for(now) <= LOST_S, "tier": k.tier,
                "state": s.state if s else "CALIBRATION",
                "state_label": s.state_label if s else "Calibration…",
                "vigilance": round(s.vigilance, 1) if s else 100.0,
                "reason": s.reason if s else "",
                "box": [k.box.x, k.box.y, k.box.w, k.box.h],
            })
        return out

    def set_person(self, person_id: int, *, enabled: bool | None = None,
                   name: str | None = None, primary: bool = False) -> None:
        """Choix de l'interface : surveiller ou non une personne, la nommer, l'afficher en grand."""
        with self._lock:
            k = self.people.tracks.get(person_id)
            if k is None:
                return
            if enabled is not None:
                k.enabled = enabled
            if name is not None:
                k.label = name.strip()[:40]
            if primary:
                self.primary_id = person_id

    def _close_people(self) -> None:
        for track_id in list(self.people.tracks):
            self.people.forget(track_id)
        self.primary_id = None
        if self._search is not None:
            self._search.close()
            self._search = None
        self._last_search = -1e9

    # ------------------------------------------------------ journal de diagnostic
    def _diagnostic_frame(self, now: float, snap: Snapshot, face_present: bool) -> None:
        """Une ligne de chiffres par image, si le journal est activé (jamais d'image)."""
        if not self.diagnostic:
            self._close_diagnostic()
            return
        try:
            if self._diag is None:
                from .diagnostics import DiagnosticLog
                from . import __version__

                self._diag = DiagnosticLog(header=(
                    f"début · version {__version__} · profil {self.profile.key} · caméra "
                    f"{self.camera} · {'CNN' + (' personnel' if self.cnn_personal else '') if self.cnn_active else 'MediaPipe seul'}"))
            issue = self.quality.issue
            self._diag.frame(now, snap, self.last_signals, face_present,
                             profile=self.profile.key, quality=issue.code if issue else "",
                             denoise=self.quality.denoise, degraded=self.quality.degraded,
                             fps=self.fps)
        except OSError:
            self.diagnostic = False      # disque plein, droits… : la surveillance continue
            self._close_diagnostic()

    def diagnostic_event(self, text: str, at: float | None = None) -> None:
        """Note un événement de l'interface (retour sur une alerte, recalibrage…).

        `at` : instant (horloge du moteur, time.monotonic) auquel le dater.
        """
        diag = self._diag
        if diag is not None:
            try:
                diag.event(text, at)
            except (OSError, ValueError):
                pass

    def _close_diagnostic(self) -> None:
        diag, self._diag = self._diag, None
        if diag is not None:
            diag.close()

    # ---------------------------------------------------------------- caméra
    def _camera_event(self, state: str, reason: str, recorder=None) -> None:
        """Change l'état de la caméra, prévient l'interface et les extensions."""
        message = CAMERA_MESSAGES[reason]
        self.camera_state, self.camera_message = state, (message if state != "ok" else "")
        level = "info" if state == "ok" else "warn"
        kind = {"ok": "camera_back", "blocked": "camera_blocked"}.get(state, "camera_lost")
        self._alert_seq += 1
        self._recent_alerts.append({"id": self._alert_seq, "time": time.time(), "kind": kind,
                                    "level": level, "message": message})
        if recorder is not None:
            recorder.add_events([Alert(kind, level, message)])
        if self.sound_enabled and state != "ok":
            sound.play("warn", self.volume)
        self.diagnostic_event(f"caméra {state} : {message}")
        if self.on_camera:
            self.on_camera(state, message)

    def _open_camera(self) -> cv2.VideoCapture | None:
        """Supervision : image plus grande, pour que les visages lointains restent lisibles."""
        if self.mode == "supervision":
            return open_camera(self.camera, SUPERVISION_SIZE)
        return open_camera(self.camera)

    def _open_with_patience(self, wait_s: float) -> cv2.VideoCapture | None:
        """Ouvre la caméra, en réessayant pendant `wait_s` (elle peut tarder à être prête)."""
        deadline = time.monotonic() + wait_s
        while True:
            cap = self._open_camera()
            if cap is not None or time.monotonic() >= deadline or self._stop.wait(1.0):
                return cap

    def _reconnect(self, cap, reason: str, recorder) -> cv2.VideoCapture | None:
        """Caméra perdue ou figée : prévient, puis réessaie jusqu'au retour ou à l'arrêt."""
        if cap is not None:
            cap.release()
        self._camera_event("lost", reason, recorder)
        attempt = 0
        while not self._stop.wait(RECONNECT_DELAYS_S[min(attempt, len(RECONNECT_DELAYS_S) - 1)]):
            attempt += 1
            cap = self._open_camera()
            if cap is not None:
                self._camera_event("ok", "ok", recorder)
                return cap
        return None

    # ---------------------------------------------------------------- boucle
    def _say(self, msg: str) -> None:
        if self.on_status:
            self.on_status(msg)

    def _run(self) -> None:
        cap = None
        detector = None
        recorder = None
        analyzer = None
        phones = _Watcher("phone", lambda: _load_phone(self._say), _phone_seen, 0.33)
        hands = _Watcher("hands", lambda: _load_hands(self._say), _hand_on_mouth, 0.33)
        t_start = time.monotonic()
        try:
            self._say("Chargement du modèle de visage…")
            detector = FaceDetector(max_faces=2, progress=self._say)
            cnn = EyeStateCNN.load() if self.use_cnn else None
            self.cnn_active = cnn is not None
            self.cnn_personal = cnn is not None and cnn.personal
            if self.use_phone and self.profile.phone_s > 0:
                self._say("Chargement de la détection du téléphone…")
                phones.ready()
                self.phone_error = phones.error
            if self.use_hands:
                self._say("Chargement de la détection des mains…")
                hands.ready()

            self._say("Ouverture de la caméra…")
            self.camera_state, self.camera_message = "ok", ""
            cap = self._open_with_patience(START_WAIT_S)
            if self._stop.is_set():
                return
            if cap is None:
                raise RuntimeError(
                    f"Caméra {self.camera} inaccessible. Vérifiez qu'aucune autre application "
                    "ne l'utilise et que l'accès est autorisé dans Paramètres > Confidentialité."
                )

            analyzer = FatigueAnalyzer(self.profile, self.tunings.get(self.profile.key))
            self.analyzer = analyzer
            self.quality.reset()
            if self.record:
                recorder = SessionRecorder(self.profile.key)
            self.running = True
            self._say("")
            t_start = time.monotonic()
            last = t_start
            portrait: Portrait | None = None
            self.portrait_key = None
            watch = CameraWatch()

            while not self._stop.is_set():
                ok, frame = cap.read()
                now = time.monotonic()
                problem = None
                if not ok:
                    if not watch.read_failed(now):
                        time.sleep(0.03)
                        continue
                    problem = "lost"
                else:
                    problem = watch.frame(now, frame)
                if problem in ("lost", "frozen"):
                    lost_at = now
                    cap = self._reconnect(cap, problem, recorder)
                    if cap is None:
                        break                       # arrêt demandé pendant la coupure
                    watch.reset()
                    if time.monotonic() - lost_at >= RECALIBRATE_AFTER_S:
                        analyzer.recalibrate()
                    continue
                if problem == "blocked" and self.camera_state != "blocked":
                    self._camera_event("blocked", "blocked", recorder)
                elif problem is None and self.camera_state == "blocked":
                    self._camera_event("ok", "ok", recorder)
                frame = cv2.flip(frame, 1)  # effet miroir, plus naturel
                if self.portrait_key is None:
                    mode = "mp" if cnn is None else "cnnp" if cnn.personal else "cnn"
                    portrait = self._load_portrait(frame, mode)
                    analyzer.portrait = portrait

                with self._lock:
                    if self._new_profile is not None:
                        # Nouveau profil = nouvelle session.
                        if recorder:
                            recorder.close(analyzer, now - t_start)
                        self._learn_portrait(analyzer)
                        if self.use_portrait and self.portrait_key:
                            portrait = Portrait.from_dict(storage.get_portrait(self.portrait_key))
                        self.profile = self._new_profile
                        self._new_profile = None
                        analyzer = FatigueAnalyzer(self.profile,
                                                   self.tunings.get(self.profile.key),
                                                   portrait if self.use_portrait else None)
                        self.analyzer = analyzer
                        recorder = SessionRecorder(self.profile.key) if self.record else None
                        t_start = now
                if self._recalibrate.is_set():
                    self._recalibrate.clear()
                    analyzer.recalibrate()

                # Image bruitée (peu de lumière) : réduction de bruit avant l'analyse.
                # La vidéo affichée reste l'image d'origine.
                analysed = denoise(frame) if self.quality.denoise else frame
                rgb = cv2.cvtColor(analysed, cv2.COLOR_BGR2RGB)
                if self.mode == "supervision":
                    # Plusieurs personnes : chacune suivie et analysée séparément (people.py).
                    snap, face = self._people_step(now, rgb, analysed, t_start, cnn)
                    if self.quality.due(now):
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        self.quality.update(now, gray, face.landmarks if face else None, self.fps)
                else:
                    faces = detector.detect(rgb, int((now - t_start) * 1000))
                    face = faces[0] if faces else None
                    metrics = None
                    if face is not None:
                        h, w = frame.shape[:2]
                        metrics = metrics_from_face(face.landmarks, face.blendshapes, face.matrix, w / h)
                        signals = {"eye_mediapipe": metrics.eye_closed, "eye_cnn": None,
                                   "ear": metrics.ear, "ear3d": metrics.ear3d,
                                   "mouth": metrics.mouth_open, "pitch_raw": metrics.pitch,
                                   "yaw_raw": metrics.yaw, "roll_raw": metrics.roll,
                                   "gaze_h": metrics.gaze_h, "distance_cm": metrics.distance_cm}
                        images = (eye_images(analysed, face.landmarks)
                                  if cnn is not None or self.on_eyes is not None else [])
                        if cnn is not None and images:
                            p_closed = float(cnn.closed_probabilities(images).mean())
                            signals["eye_cnn"] = p_closed
                            metrics.eye_closed = 0.5 * metrics.eye_closed + 0.5 * p_closed
                        signals["eye_fused"] = metrics.eye_closed
                        self.last_signals = signals
                        if self.on_eyes is not None:
                            self.on_eyes(now, images, signals["eye_mediapipe"])
                    else:
                        self.last_signals = {}

                    phone = None
                    if self.use_phone and self.profile.phone_s > 0 and phones.ready():
                        phone = phones.update(now, rgb)
                    else:
                        phones.seen = None   # pas de résultat périmé si on réactive
                    self.phone_error = phones.error

                    if self.quality.due(now):
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        self.quality.update(now, gray, face.landmarks if face else None, self.fps)
                    if metrics is not None:
                        # Dernière mesure des verres (prise toutes les 0,5 s), pour le test guidé.
                        self.last_signals["eye_level"] = self.quality.metrics.get("eye_level")
                        self.last_signals["eye_spread"] = self.quality.metrics.get("eye_spread")
                        metrics.eyes_hidden = self.quality.sunglasses
                        metrics.eyes_degraded = self.quality.degraded
                        if self.use_hands and hands.ready():
                            metrics.hand_mouth = hands.update(now, rgb, face.landmarks)
                        else:
                            hands.seen = None
                        self.last_signals["jaw"] = metrics.jaw

                    snap = analyzer.update(now, metrics, len(faces), phone)
                issue = self.quality.issue
                snap.quality = issue.code if issue else ""
                self.latest = snap
                if self.mode != "supervision":
                    self.analyzer = analyzer
                dt = now - last
                last = now
                if dt > 0:
                    self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt

                self._diagnostic_frame(now, snap, face is not None)

                if snap.alerts:
                    for a in snap.alerts:
                        self._alert_seq += 1
                        self._recent_alerts.append({
                            "id": self._alert_seq, "time": time.time(), "kind": a.kind,
                            "level": a.level, "message": a.message})
                    if recorder:
                        recorder.add_events(snap.alerts)
                    if self.sound_enabled:
                        worst = max(snap.alerts,
                                    key=lambda a: ("info", "warn", "alarm").index(a.level))
                        sound.play(worst.level, self.volume)
                if self.on_update:
                    self.on_update(frame, snap, face)
        except Exception as exc:  # remonté à l'interface plutôt que de tuer le thread en silence
            if self.on_error:
                self.on_error(str(exc))
        finally:
            self.running = False
            self._close_diagnostic()
            self._close_people()
            phones.close()
            hands.close()
            if recorder and analyzer:
                self.last_session_s = time.monotonic() - t_start
                recorder.close(analyzer, self.last_session_s)
                self.last_session_id = recorder.last_session_id
            try:
                self._learn_portrait(analyzer)
            except Exception:  # noqa: BLE001 — un portrait non enregistré n'est jamais bloquant
                pass
            if cap is not None:
                cap.release()
            if detector is not None:
                detector.close()
