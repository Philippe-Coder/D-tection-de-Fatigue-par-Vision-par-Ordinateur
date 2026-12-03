"""Moteur : caméra -> visage -> mesures -> analyse, dans un thread dédié."""
from __future__ import annotations

import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import cv2
import numpy as np

from . import alerts as sound
from .analyzer import FatigueAnalyzer, Snapshot
from .config import Profile, get_profile
from .detector import Face, FaceDetector
from .eye_cnn import EyeStateCNN, eye_images
from .features import metrics_from_face
from .quality import QualityMonitor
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


def open_camera(index: int) -> cv2.VideoCapture | None:
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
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
                 on_status: Callable[[str], None] | None = None):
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
            cap = open_camera(self.camera)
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
            fails = 0
            last = t_start
            portrait: Portrait | None = None
            self.portrait_key = None

            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 30:
                        raise RuntimeError("Le flux de la caméra s'est interrompu.")
                    time.sleep(0.03)
                    continue
                fails = 0
                frame = cv2.flip(frame, 1)  # effet miroir, plus naturel
                now = time.monotonic()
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

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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
                    images = (eye_images(frame, face.landmarks)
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
                    if self.use_hands and hands.ready():
                        metrics.hand_mouth = hands.update(now, rgb, face.landmarks)
                    else:
                        hands.seen = None
                    self.last_signals["jaw"] = metrics.jaw

                snap = analyzer.update(now, metrics, len(faces), phone)
                issue = self.quality.issue
                snap.quality = issue.code if issue else ""
                self.latest = snap
                self.analyzer = analyzer
                dt = now - last
                last = now
                if dt > 0:
                    self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt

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
