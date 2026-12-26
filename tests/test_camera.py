"""Caméra perdue, figée ou masquée : la surveillance ne s'arrête jamais en silence."""
import os
import threading
import time

import numpy as np
import pytest

from fatigue_guard import engine as engine_mod
from fatigue_guard.engine import CameraWatch

RNG = np.random.default_rng(3)


def noisy():
    """Image de webcam ordinaire : un capteur a toujours un peu de bruit."""
    return RNG.integers(90, 140, (240, 320, 3), dtype=np.uint8)


# ------------------------------------------------------------------ CameraWatch
def test_read_failures_must_last_before_the_camera_is_declared_lost():
    w = CameraWatch()
    assert not w.read_failed(0.0)
    assert not w.read_failed(engine_mod.CAMERA_FAIL_S - 0.1)
    assert w.read_failed(engine_mod.CAMERA_FAIL_S)
    w.frame(3.0, noisy())                       # une image revient : compteur remis à zéro
    assert not w.read_failed(3.1)


def test_frozen_and_black_images_are_recognised():
    w = CameraWatch()
    frozen = noisy()
    assert w.frame(0.0, frozen) is None
    assert w.frame(engine_mod.FROZEN_S - 0.5, frozen) is None
    assert w.frame(engine_mod.FROZEN_S + 0.1, frozen) == "frozen"
    assert w.frame(10.0, noisy()) is None       # l'image bouge de nouveau

    black = np.zeros((240, 320, 3), np.uint8)
    assert w.frame(20.0, black) is None
    assert w.frame(20.0 + engine_mod.BLACK_S, black) == "blocked"
    # Une pièce sombre n'est pas une image noire.
    dark = np.full((240, 320, 3), 25, np.uint8)
    assert CameraWatch().frame(0.0, dark) is None


def test_normal_video_is_never_flagged():
    w = CameraWatch()
    assert all(w.frame(t * 0.033, noisy()) is None for t in range(400))


# ------------------------------------------------------------------ moteur
class Camera:
    """Fausse caméra : `script(n)` renvoie l'image n, ou None pour une lecture en échec."""

    def __init__(self, script):
        self.script, self.n, self.released = script, 0, False

    def read(self):
        time.sleep(0.01)
        frame = self.script(self.n)
        self.n += 1
        return (frame is not None), frame

    def release(self):
        self.released = True


def run_engine(monkeypatch, cameras, until, timeout=30.0):
    """Lance le moteur sur une suite de caméras (None = ouverture impossible)."""
    monkeypatch.setattr(engine_mod, "CAMERA_FAIL_S", 0.3)
    monkeypatch.setattr(engine_mod, "FROZEN_S", 0.5)
    monkeypatch.setattr(engine_mod, "BLACK_S", 0.3)
    monkeypatch.setattr(engine_mod, "RECONNECT_DELAYS_S", (0.1,))
    queue = list(cameras)
    opened = []

    def fake_open(_index):
        cam = queue.pop(0) if queue else None
        opened.append(cam)
        return cam

    monkeypatch.setattr(engine_mod, "open_camera", fake_open)
    events, statuses = [], []
    done = threading.Event()
    eng = engine_mod.Engine("bureau", sound_enabled=False, record=False, use_cnn=False,
                            use_phone=False, use_hands=False,
                            on_camera=lambda s, m: (events.append((s, m)), statuses.append(
                                eng.status())))
    eng.start()
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not until(events):
            time.sleep(0.05)
        done.set()
        alive = eng._thread.is_alive()
    finally:
        eng.stop()
    return eng, events, statuses, opened, alive


def test_lost_camera_is_announced_then_reconnected(monkeypatch):
    first = Camera(lambda n: noisy() if n < 40 else None)     # tombe en panne après ~0,4 s
    second = Camera(lambda n: noisy())
    eng, events, statuses, opened, alive = run_engine(
        monkeypatch, [first, None, None, second], lambda ev: ("ok", ) in [e[:1] for e in ev])
    assert [e[0] for e in events] == ["lost", "ok"]
    assert alive                                  # la surveillance a continué
    assert first.released
    assert opened.count(None) == 2                # deux essais ratés avant le retour
    lost = statuses[0]
    assert lost["state"] == "CAMERA" and lost["state_label"] == "Caméra perdue"
    assert lost["camera"] == "lost" and "Reconnexion" in lost["reason"]
    kinds = [a["kind"] for a in eng.status()["recent_alerts"]]
    assert kinds[-2:] == ["camera_lost", "camera_back"]


def test_frozen_image_triggers_a_reconnection(monkeypatch):
    still = noisy()
    eng, events, _, _, alive = run_engine(
        monkeypatch, [Camera(lambda n: still), Camera(lambda n: noisy())],
        lambda ev: len(ev) >= 2)
    assert [e[0] for e in events] == ["lost", "ok"] and alive
    assert "figée" in events[0][1]


def test_black_image_warns_without_reopening(monkeypatch):
    cam = Camera(lambda n: np.zeros((240, 320, 3), np.uint8) if n < 80 else noisy())
    eng, events, statuses, opened, alive = run_engine(monkeypatch, [cam],
                                                      lambda ev: len(ev) >= 2)
    assert [e[0] for e in events] == ["blocked", "ok"]
    assert len(opened) == 1                       # pas de réouverture pour un cache fermé
    assert statuses[0]["state_label"] == "Caméra masquée"


def test_camera_slow_to_start_is_waited_for(monkeypatch):
    cam = Camera(lambda n: noisy())
    eng, events, _, opened, alive = run_engine(
        monkeypatch, [None, cam], lambda ev: False, timeout=3.0)
    assert alive and eng.camera_state == "ok" and opened[:2] == [None, cam]


def test_status_is_unchanged_when_the_camera_is_fine():
    eng = engine_mod.Engine("bureau", record=False)
    eng.running = True
    data = eng.status()
    assert data["camera"] == "ok" and data["state"] != "CAMERA"
    eng.camera_state, eng.camera_message = "lost", "Caméra perdue"
    assert eng.status()["state"] == "CAMERA"
    eng.running = False
    assert eng.status()["camera"] == "ok"         # à l'arrêt : rien à signaler


# ------------------------------------------------------------------ interface
pytest.importorskip("PySide6")


def test_window_warns_even_when_hidden(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard import alerts
    from fatigue_guard import settings as store
    from fatigue_guard.ui import window as win_mod

    win_mod.create_app()
    monkeypatch.setattr(store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(alerts, "loop", lambda *a, **k: None)
    w = win_mod.MainWindow(store.Settings(), port=8796, persist=False)
    shown = []
    monkeypatch.setattr(w.tray, "showMessage", lambda *a: shown.append(a))
    monkeypatch.setattr(w, "_starting", lambda: True)
    try:
        w._on_camera("lost", engine_mod.CAMERA_MESSAGES["lost"])
        assert w.home.camera_banner.isVisibleTo(w.home)
        assert "Caméra perdue" in w.side_state.text()
        assert shown and "Caméra perdue" in shown[-1][0]
        w._on_camera("ok", engine_mod.CAMERA_MESSAGES["ok"])
        assert not w.home.camera_banner.isVisibleTo(w.home)
        assert "retrouvée" in shown[-1][1]
        monkeypatch.setattr(w, "_starting", lambda: False)
        w._on_camera("lost", "x")                 # après l'arrêt : ignoré
        assert not w.home.camera_banner.isVisibleTo(w.home)
        w._on_error("Caméra 0 inaccessible.")     # arrêt sur erreur : notification aussi
        assert "surveillance arrêtée" in shown[-1][0]
    finally:
        w.server.stop()
        w.tray.hide()
        w.deleteLater()
