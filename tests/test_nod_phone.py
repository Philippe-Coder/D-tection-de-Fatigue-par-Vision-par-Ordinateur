"""Hochements de tête (somnolence) et téléphone en main : scénarios simulés."""
import time

import numpy as np
import pytest

from fatigue_guard.analyzer import DISTRAIT, SOMNOLENT, NodDetector
from test_analyzer import DT, FPS, Sim, face


def drive(sim, seconds, pitch=lambda s: 0.0, eye=lambda s: 0.08, phone=None, **kw):
    """Fait avancer l'analyseur ; `pitch`, `eye` et `phone` dépendent du temps écoulé."""
    for i in range(int(round(seconds * FPS))):
        s = i * DT
        p = phone(s) if callable(phone) else phone
        sim.snap = sim.an.update(sim.t, face(pitch=pitch(s), eye=eye(s), **kw), 1, p)
        sim.alerts.extend(sim.snap.alerts)
        sim.t += DT
    return sim.snap


def nod(sim, depth=25.0, down_s=0.6, hold_s=0.2, up_s=0.5, eyes_closed=True):
    """La tête tombe en avant, reste un instant, puis se redresse d'un coup."""
    def pitch(s):
        if s < down_s:
            return depth * s / down_s
        if s < down_s + hold_s:
            return depth
        return depth * max(0.0, 1 - (s - down_s - hold_s) / up_s)

    closed = 0.9 if eyes_closed else 0.08
    drive(sim, down_s + hold_s + up_s, pitch, eye=lambda s: closed if s < down_s + hold_s else 0.08)
    return drive(sim, 2.0)  # retour au calme


def nod_alerts(sim):
    return [a for a in sim.alerts if a.kind == "nodding"]


# ------------------------------------------------------------------ hochements
def test_single_nod_warns_at_desk():
    sim = Sim("bureau").calibrate()
    drive(sim, 3.0)
    snap = nod(sim)
    alerts = nod_alerts(sim)
    assert len(alerts) == 1 and alerts[0].level == "warn"
    assert snap.nods == 1
    assert not snap.alarm


def test_repeated_nods_raise_the_alarm():
    sim = Sim("bureau").calibrate()
    drive(sim, 3.0)
    nod(sim)
    drive(sim, 20.0)
    snap = nod(sim)
    assert any(a.level == "alarm" for a in nod_alerts(sim))
    assert snap.nods == 2
    assert snap.fatigue > 20


def test_one_nod_while_driving_is_an_alarm():
    sim = Sim("conduite").calibrate()
    drive(sim, 3.0)
    nod(sim)
    alerts = nod_alerts(sim)
    assert alerts and alerts[0].level == "alarm"
    assert sim.snap.state == SOMNOLENT or any(a.level == "alarm" for a in sim.alerts)


def test_glancing_at_the_keyboard_is_not_a_nod():
    """Même mouvement, mais les yeux restent ouverts : on regarde le clavier."""
    sim = Sim("bureau").calibrate()
    drive(sim, 3.0)
    for _ in range(5):
        nod(sim, eyes_closed=False)
    assert not nod_alerts(sim)
    assert sim.snap.nods == 0


def test_slowly_lowering_the_head_is_not_a_nod():
    """Baisser lentement la tête pour lire, puis y rester, n'est pas un piqué du nez."""
    sim = Sim("bureau").calibrate()
    drive(sim, 3.0)
    drive(sim, 4.0, pitch=lambda s: 25 * s / 4.0, eye=lambda s: 0.9)
    drive(sim, 3.0, pitch=lambda s: 25.0, eye=lambda s: 0.9)
    assert not nod_alerts(sim)


def test_small_bob_is_not_a_nod():
    sim = Sim("bureau").calibrate()
    drive(sim, 3.0)
    for _ in range(5):
        nod(sim, depth=8.0)
    assert not nod_alerts(sim)


def test_head_that_drops_and_stays_down_is_not_a_nod():
    """Sans redressement rapide, c'est la règle « tête baissée » qui s'en charge."""
    sim = Sim("bureau").calibrate()
    drive(sim, 3.0)
    drive(sim, 0.6, pitch=lambda s: 25 * s / 0.6, eye=lambda s: 0.9)
    drive(sim, 5.0, pitch=lambda s: 25.0, eye=lambda s: 0.9)
    assert not nod_alerts(sim)


def test_jitter_with_head_back_is_not_a_nod():
    """Cas mesuré : tête en arrière, l'angle saute de ±10° et les yeux semblent fermés."""
    rng = np.random.default_rng(3)
    det = NodDetector()
    t = 0.0
    hits = 0
    for _ in range(int(30 * FPS)):
        hits += det.update(t, -30 + rng.uniform(-14, 14), bool(rng.random() < 0.7))
        t += DT
    assert hits == 0


# ------------------------------------------------------------------- téléphone
def test_phone_in_hand_while_studying():
    sim = Sim("etude").calibrate()
    drive(sim, 7.0, phone=True)
    assert "phone" not in sim.kinds()           # 8 s de tolérance en étude
    snap = drive(sim, 2.0, phone=True)
    alerts = [a for a in sim.alerts if a.kind == "phone"]
    assert alerts and alerts[0].level == "warn"
    assert snap.state == DISTRAIT
    assert snap.phone and snap.reason == "Téléphone en main"
    snap = drive(sim, 3.0, phone=False)
    assert snap.state != DISTRAIT and not snap.phone


@pytest.mark.parametrize("profile, level", [("conduite", "alarm"), ("examen", "alarm")])
def test_phone_is_an_alarm_when_driving_or_in_exam(profile, level):
    sim = Sim(profile).calibrate()
    drive(sim, 2.5, phone=True)
    alerts = [a for a in sim.alerts if a.kind == "phone"]
    assert alerts and alerts[0].level == level


def test_phone_flicker_is_bridged():
    """Le détecteur rate parfois le téléphone : quelques trous ne remettent pas à zéro."""
    sim = Sim("etude").calibrate()
    drive(sim, 10.0, phone=lambda s: (s % 1.0) < 0.66)
    assert "phone" in sim.kinds()


def test_phone_ignored_for_screen_comfort_and_when_not_searched():
    screen = Sim("ecran").calibrate()
    drive(screen, 30.0, phone=True)
    assert "phone" not in screen.kinds()
    unknown = Sim("examen").calibrate()
    drive(unknown, 10.0, phone=None)            # détection désactivée
    assert "phone" not in unknown.kinds()
    assert not unknown.snap.phone


def test_desk_tolerates_a_quick_look_at_the_phone():
    sim = Sim("bureau").calibrate()
    drive(sim, 15.0, phone=True)
    assert "phone" not in sim.kinds()
    drive(sim, 6.0, phone=True)
    assert [a.level for a in sim.alerts if a.kind == "phone"] == ["info"]


# ------------------------------------------------------------------- moteur
class _StubDetector:
    instances = []

    def __init__(self, progress=None):
        self.calls = 0
        self.closed = False
        _StubDetector.instances.append(self)

    def detect(self, frame_rgb):
        self.calls += 1
        return [object()]

    def close(self):
        self.closed = True


def test_phone_watcher_runs_in_background_and_reuses_last_result(monkeypatch):
    from fatigue_guard import engine as engine_mod
    from fatigue_guard import objects

    monkeypatch.setattr(objects, "PhoneDetector", _StubDetector)
    watcher = engine_mod._Watcher("phone", lambda: engine_mod._load_phone(None), engine_mod._phone_seen)
    assert watcher.ready()
    frame = np.zeros((48, 64, 3), np.uint8)
    assert watcher.update(0.0, frame) is None       # premier résultat pas encore connu
    deadline = time.monotonic() + 5
    while watcher.update(0.1, frame) is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert watcher.seen is True
    calls = watcher._detector.calls
    for _ in range(10):                             # moins de 0,33 s : pas de nouvelle recherche
        watcher.update(0.2, frame)
    assert watcher._detector.calls == calls
    watcher.close()
    assert watcher._detector.closed


def test_phone_watcher_failure_disables_search_quietly(monkeypatch):
    from fatigue_guard import engine as engine_mod
    from fatigue_guard import objects

    def broken(progress=None):
        raise RuntimeError("hors ligne")

    monkeypatch.setattr(objects, "PhoneDetector", broken)
    watcher = engine_mod._Watcher("phone", lambda: engine_mod._load_phone(None), engine_mod._phone_seen)
    assert not watcher.ready()
    assert not watcher.ready()                      # pas de nouvel essai à chaque image
    assert watcher.error == "hors ligne"
    watcher.close()


def test_engine_searches_phone_only_when_enabled(monkeypatch):
    from fatigue_guard import engine as engine_mod
    from fatigue_guard import objects

    class Camera:
        def read(self):
            time.sleep(0.02)
            return True, np.full((480, 640, 3), 128, np.uint8)

        def release(self):
            pass

    _StubDetector.instances.clear()
    monkeypatch.setattr(engine_mod, "open_camera", lambda index: Camera())
    monkeypatch.setattr(objects, "PhoneDetector", _StubDetector)
    eng = engine_mod.Engine("etude", sound_enabled=False, record=False, use_cnn=False)
    eng.start()
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not (
                _StubDetector.instances and _StubDetector.instances[0].calls >= 3):
            time.sleep(0.1)
        eng.use_phone = False                       # coupé depuis les réglages
        time.sleep(0.5)
        calls = _StubDetector.instances[0].calls
        time.sleep(1.0)
        assert _StubDetector.instances[0].calls == calls
        assert eng.running and not eng.phone_error
    finally:
        eng.stop()
    assert _StubDetector.instances[0].closed


def test_engine_skips_phone_model_for_screen_profile(monkeypatch):
    from fatigue_guard import engine as engine_mod
    from fatigue_guard import objects

    class Camera:
        def read(self):
            time.sleep(0.02)
            return True, np.full((480, 640, 3), 128, np.uint8)

        def release(self):
            pass

    _StubDetector.instances.clear()
    monkeypatch.setattr(engine_mod, "open_camera", lambda index: Camera())
    monkeypatch.setattr(objects, "PhoneDetector", _StubDetector)
    eng = engine_mod.Engine("ecran", sound_enabled=False, record=False, use_cnn=False)
    eng.start()
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not eng.running:
            time.sleep(0.1)
        time.sleep(0.5)
    finally:
        eng.stop()
    assert not _StubDetector.instances              # modèle jamais chargé


def test_real_phone_model_on_a_blank_image():
    """Le vrai modèle se charge et ne voit pas de téléphone dans une image unie."""
    from fatigue_guard.objects import PhoneDetector

    det = PhoneDetector()
    try:
        assert det.detect(np.full((480, 640, 3), 128, np.uint8)) == []
    finally:
        det.close()
