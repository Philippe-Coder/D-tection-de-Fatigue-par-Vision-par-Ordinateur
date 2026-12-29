"""Robustesse de l'image : réduction de bruit, mode dégradé, caméra lente."""
import time

import numpy as np

from fatigue_guard import engine as engine_mod
from fatigue_guard import quality
from fatigue_guard.analyzer import FatigueAnalyzer
from fatigue_guard.config import get_profile
from fatigue_guard.features import FaceMetrics

FPS = 30
DT = 1.0 / FPS
RNG = np.random.default_rng(5)


# ------------------------------------------------------------------ réduction de bruit
def test_denoise_keeps_the_image_size_and_halves_the_noise():
    noisy = np.clip(RNG.normal(80, 10, (480, 640, 3)), 0, 255).astype(np.uint8)
    out = quality.denoise(noisy)
    assert out.shape == noisy.shape and out.dtype == np.uint8
    before = quality.frame_noise(noisy[..., 0])
    after = quality.frame_noise(out[..., 0])
    assert after < 0.6 * before


def test_engine_denoises_only_noisy_images(monkeypatch):
    """Image bruitée : l'analyse reçoit l'image débruitée ; image propre : intacte."""
    calls = []
    real = quality.denoise
    monkeypatch.setattr(engine_mod, "denoise", lambda f: (calls.append(1), real(f))[1])

    def camera(noise):
        class Cam:
            def read(self):
                time.sleep(0.01)
                base = RNG.integers(100, 103, (240, 320, 3)).astype(np.float32)  # jamais figée
                return True, np.clip(base + RNG.normal(0, noise, base.shape), 0, 255).astype(np.uint8)

            def release(self):
                pass
        return Cam()

    for noise, expect in ((12.0, True), (0.0, False)):
        calls.clear()
        monkeypatch.setattr(engine_mod, "open_camera", lambda _i, n=noise: camera(n))
        eng = engine_mod.Engine("bureau", sound_enabled=False, record=False, use_cnn=False,
                                use_phone=False, use_hands=False)
        eng.start()
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not (eng.running and eng.quality.metrics):
                time.sleep(0.05)
            time.sleep(1.5)                     # quelques mesures de qualité (toutes les 0,5 s)
        finally:
            eng.stop()
        assert bool(calls) is expect, noise
        assert eng.quality.denoise is expect


# ------------------------------------------------------------------ mode dégradé
class Sim:
    def __init__(self, profile="bureau"):
        self.an = FatigueAnalyzer(get_profile(profile))
        self.t = 0.0
        self.snap = None
        self.alerts = []

    def step(self, pitch, eye=0.08, degraded=False):
        m = FaceMetrics(eye_closed=eye, mouth_open=0.02, pitch=pitch, yaw=0.0, roll=0.0,
                        distance_cm=60.0, jaw=0.8, eyes_degraded=degraded)
        self.snap = self.an.update(self.t, m, 1)
        self.alerts += self.snap.alerts
        self.t += DT

    def hold(self, seconds, **kw):
        for _ in range(int(seconds * FPS)):
            self.step(0.0, **kw)

    def nod(self, fall_s=0.9, rise_s=0.25, depth=24.0, **kw):
        """Tête qui tombe puis se relève ; `eye` = ce que lit la caméra pendant ce temps."""
        n_fall, n_rise = int(fall_s * FPS), int(rise_s * FPS)
        for i in range(n_fall):
            self.step(depth * (i + 1) / n_fall, **kw)
        for _ in range(int(0.2 * FPS)):
            self.step(depth, **kw)
        for i in range(n_rise + FPS):
            self.step(depth * max(0.0, 1 - (i + 1) / n_rise), **kw)


def calibrated(degraded=False):
    sim = Sim()
    sim.hold(6, degraded=degraded)
    assert sim.an.calibrated
    sim.hold(3, degraded=degraded)
    return sim


def test_degraded_image_adds_the_head_shape_as_a_backup():
    """Dans le noir, la caméra lit « yeux ouverts » pendant un vrai hochement."""
    clear = calibrated(degraded=False)
    clear.nod(eye=0.08)                         # image nette : yeux ouverts = coup d'œil voulu
    assert clear.snap.nods == 0 and not clear.snap.eyes_degraded

    dark = calibrated(degraded=True)
    dark.nod(eye=0.08, degraded=True)           # même mouvement, image dégradée
    assert dark.snap.nods == 1 and dark.snap.eyes_degraded
    assert "nodding" in {a.kind for a in dark.alerts}


def test_degraded_mode_still_ignores_a_simple_glance():
    sim = calibrated(degraded=True)
    sim.nod(fall_s=0.35, rise_s=0.35, eye=0.08, degraded=True)   # descend et remonte posément
    assert sim.snap.nods == 0


def test_a_nod_seen_by_both_detectors_counts_once():
    sim = calibrated(degraded=True)
    sim.nod(eye=0.9, degraded=True)             # yeux lus fermés ET forme de hochement
    assert sim.snap.nods == 1


def test_eye_rules_stay_active_in_degraded_mode():
    """Le mode dégradé ajoute un renfort, il ne coupe jamais l'alarme des yeux."""
    sim = calibrated(degraded=True)
    sim.hold(2.5, eye=0.9, degraded=True)
    assert "microsleep" in {a.kind for a in sim.alerts}


# ------------------------------------------------------------------ caméra lente
def test_slow_camera_stops_judging_blink_duration():
    for fps, measurable in ((30, True), (8, False)):
        an = FatigueAnalyzer(get_profile("bureau"))
        t, dt = 0.0, 1.0 / fps
        snap = None
        for _ in range(int(8 * fps)):
            snap = an.update(t, FaceMetrics(eye_closed=0.08, mouth_open=0.02, pitch=0, yaw=0,
                                            roll=0, distance_cm=60, jaw=0.8), 1)
            t += dt
        assert snap.blinks_measurable is measurable, fps
