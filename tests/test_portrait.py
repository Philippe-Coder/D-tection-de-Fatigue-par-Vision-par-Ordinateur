"""Portrait personnel (niveau 1) : repères appris d'une session à l'autre."""
import os

import pytest

from fatigue_guard import storage
from fatigue_guard.analyzer import FatigueAnalyzer
from fatigue_guard.config import get_profile
from fatigue_guard.features import FaceMetrics
from fatigue_guard.learning import portrait as pt

FPS = 30


def face(eye=0.08, mouth=0.02, jaw=1.0, hidden=False, pitch=0.0):
    return FaceMetrics(eye_closed=eye, mouth_open=mouth, pitch=pitch, yaw=0.0, roll=0.0,
                       gaze_h=0.0, distance_cm=60.0, jaw=jaw, eyes_hidden=hidden)


def established(**values):
    """Portrait établi (assez de sessions) avec ces valeurs."""
    return pt.Portrait(pt.MIN_SESSIONS, dict(values), {k: pt.MIN_SESSIONS for k in values})


class Sim:
    def __init__(self, portrait=None, profile="bureau"):
        self.an = FatigueAnalyzer(get_profile(profile), None, portrait)
        self.t = 0.0
        self.alerts = []

    def run(self, seconds, **kw):
        snap = None
        for _ in range(int(seconds * FPS)):
            snap = self.an.update(self.t, face(**kw), 1)
            self.alerts += snap.alerts
            self.t += 1 / FPS
        return snap

    def kinds(self):
        return {a.kind for a in self.alerts}


# ------------------------------------------------------------------ fusion
def test_portrait_is_not_used_before_enough_sessions():
    p = None
    for i in range(pt.MIN_SESSIONS - 1):
        p = pt.merge(p, {"eye_rest": 0.08})
        assert p.get("eye_rest") is None
    p = pt.merge(p, {"eye_rest": 0.10})
    assert p.sessions == pt.MIN_SESSIONS
    assert p.get("eye_rest") == pytest.approx((0.08 + 0.08 + 0.10) / 3)


def test_portrait_moves_slowly_and_ignores_odd_sessions():
    p = established(eye_rest=0.08, blink_ms=150.0)
    p = pt.merge(p, {"eye_rest": 0.12})                 # 4e session : moyenne simple
    assert p.get("eye_rest") == pytest.approx(0.08 + 0.04 / 4)
    for _ in range(4):
        p = pt.merge(p, {"eye_rest": 0.09})
    old = p.get("eye_rest")
    p = pt.merge(p, {"eye_rest": old + 0.05})           # portrait établi : poids fixe, lent
    assert p.get("eye_rest") == pytest.approx(old + pt.SLOW_ALPHA * 0.05)
    before = p.get("eye_rest")
    p = pt.merge(p, {"eye_rest": 0.30})                 # session atypique : ignorée
    assert p.get("eye_rest") == before
    p = pt.merge(p, {"blink_ms": 5000.0})               # hors bornes : ignorée
    assert p.get("blink_ms") == 150.0


def test_portrait_roundtrip_and_description():
    p = established(eye_rest=0.08, blink_ms=140.0, blink_rate=16.0, jaw_rest=1.0)
    again = pt.Portrait.from_dict(p.to_dict())
    assert again == p
    line = pt.describe(pt.camera_key(0, 640, 480, True), p)
    assert "caméra 0, 640×480" in line and "140 ms" in line and "16 clignements/min" in line
    assert "en cours, 1 session sur 3" in pt.describe("0:640x480:mp", pt.Portrait(1))


def test_sampler_needs_enough_calm_time():
    s = pt.Sampler()
    for i in range(300):
        s.add_frame(i * 0.2, 0.2, 0.1, 1.0)
    assert s.summary() is None                          # 60 s seulement
    for i in range(300, 700):
        s.add_frame(i * 0.2, 0.2, 0.1, 1.0)
    out = s.summary()
    assert out["eye_rest"] == pytest.approx(0.1) and out["jaw_rest"] == pytest.approx(1.0)
    assert "blink_ms" not in out                        # pas assez de clignements


# ------------------------------------------------------------------ analyseur
def test_tired_start_cannot_desensitize_eye_closure():
    """Calibration les yeux mi-clos : sans portrait, des yeux à 0,55 passent inaperçus."""
    for portrait, expected in ((None, False), (established(eye_rest=0.08), True)):
        sim = Sim(portrait)
        sim.run(6, eye=0.30)
        assert sim.an.calibrated
        sim.run(4, eye=0.55)
        assert ("microsleep" in sim.kinds()) is expected
        assert sim.an.portrait_used is expected
    assert sim.an.base_eye == pytest.approx(0.08 + pt.EYE_MARGIN)


def test_portrait_never_makes_detection_less_sensitive():
    sim = Sim(established(eye_rest=0.25, jaw_rest=0.8))
    sim.run(6, eye=0.05, jaw=1.0)
    assert sim.an.base_eye == pytest.approx(0.05)       # session plus ouverte : gardée
    # Menton : la référence ne peut que baisser (bâillement caché repéré plus tôt).
    assert sim.an.base_jaw == pytest.approx(0.8 * (1 + pt.JAW_MARGIN))


def test_sunglasses_at_start_take_eye_reference_from_portrait():
    sim = Sim(established(eye_rest=0.07))
    sim.run(6, eye=0.02, hidden=True)
    assert sim.an.calibrated and sim.an.base_eye == pytest.approx(0.07)
    assert sim.an.portrait_used


def test_talking_during_calibration_keeps_personal_jaw():
    sim = Sim(established(jaw_rest=1.0))
    sim.run(6, jaw=1.25)
    assert sim.an.base_jaw == pytest.approx(1.0 * (1 + pt.JAW_MARGIN))


def test_comfort_thresholds_are_bounded_and_locked_when_driving():
    p = established(blink_ms=400.0, blink_rate=6.0)
    assert FatigueAnalyzer(get_profile("bureau"), None, p)._comfort() == (0.26, 4.0)
    assert FatigueAnalyzer(get_profile("conduite"), None, p)._comfort() == (0.18, 7.0)
    assert FatigueAnalyzer(get_profile("examen"), None, p)._comfort() == (0.18, 7.0)
    assert FatigueAnalyzer(get_profile("bureau"))._comfort() == (0.18, 7.0)
    # Clignements très courts : jamais en dessous du réglage d'usine.
    short = established(blink_ms=60.0, blink_rate=40.0)
    assert FatigueAnalyzer(get_profile("bureau"), None, short)._comfort() == (0.18, 7.0)


def test_calm_session_feeds_the_sampler_but_not_odd_moments():
    sim = Sim()
    sim.run(6)
    for _ in range(40):                                 # ~150 s calmes, un clignement / 3,6 s
        sim.run(3.4, jaw=1.0)
        sim.run(0.2, eye=0.85, jaw=1.0)
    sim.run(20, pitch=30)                               # tête baissée : pas un moment calme
    out = sim.an.sampler.summary()
    assert out is not None
    assert out["eye_rest"] == pytest.approx(0.08)
    assert out["jaw_rest"] == pytest.approx(1.0)
    assert 150 <= out["blink_ms"] <= 250
    assert 10 <= out["blink_rate"] <= 22
    assert out["calm_s"] < 160


# ------------------------------------------------------------------ moteur et stockage
def test_engine_saves_portrait_per_camera(tmp_path, monkeypatch):
    from fatigue_guard.engine import Engine

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "h.db")
    engine = Engine("bureau", 0, record=False)
    engine.portrait_key = pt.camera_key(0, 640, 480, True)

    class FakeAnalyzer:
        class sampler:
            @staticmethod
            def summary():
                return {"calm_s": 300.0, "eye_rest": 0.09, "blink_ms": 150.0}

    for _ in range(pt.MIN_SESSIONS):
        engine._learn_portrait(FakeAnalyzer())
    saved = pt.Portrait.from_dict(storage.get_portrait(engine.portrait_key))
    assert saved.sessions == pt.MIN_SESSIONS and saved.get("eye_rest") == pytest.approx(0.09)
    assert storage.get_portrait(pt.camera_key(1, 640, 480, True)) is None   # autre caméra

    engine.use_portrait = False
    engine._learn_portrait(FakeAnalyzer())
    assert pt.Portrait.from_dict(storage.get_portrait(engine.portrait_key)).sessions == 3

    from fatigue_guard.learning.tuning import describe_portraits
    assert "caméra 0, 640×480" in describe_portraits()[0]
    storage.clear_learning()
    assert storage.portraits() == {}


def test_engine_loop_loads_the_portrait_of_its_camera(tmp_path, monkeypatch):
    """Moteur complet, fausse caméra 320×240 : le portrait de cette caméra est chargé."""
    import time

    import numpy as np

    from fatigue_guard import engine as engine_mod

    class Camera:
        def read(self):
            time.sleep(0.02)
            return True, np.full((240, 320, 3), 120, np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "h.db")
    monkeypatch.setattr(engine_mod, "open_camera", lambda index: Camera())
    key = pt.camera_key(0, 320, 240, False)
    storage.save_portrait(key, established(eye_rest=0.06).to_dict())
    eng = engine_mod.Engine("bureau", sound_enabled=False, record=False, use_cnn=False,
                            use_phone=False, use_hands=False)
    eng.start()
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not (
                eng.analyzer is not None and eng.analyzer.portrait is not None):
            time.sleep(0.1)
    finally:
        eng.stop()
    assert eng.portrait_key == key
    assert eng.analyzer.portrait.get("eye_rest") == pytest.approx(0.06)


# ------------------------------------------------------------------ interface
pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard.ui.window import create_app

    return create_app()


def test_settings_toggle_and_summary(qapp, tmp_path, monkeypatch):
    from fatigue_guard import alerts
    from fatigue_guard import settings as store
    from fatigue_guard.ui import window as win_mod

    monkeypatch.setattr(store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(alerts, "loop", lambda *a, **k: None)
    storage.save_portrait("0:640x480:cnn", established(eye_rest=0.08).to_dict())
    w = win_mod.MainWindow(store.Settings(), port=8794, persist=False)
    try:
        assert w.engine.use_portrait is True
        assert "Repères personnels (caméra 0, 640×480)" in w.settings_page.learned.text()
        w.settings_page.portrait.setChecked(False)
        assert w.engine.use_portrait is False
        assert "Repères" not in w.settings_page.learned.text()
    finally:
        w.engine.stop(wait=True)
        w.server.stop()
        w.tray.hide()
        w.deleteLater()
