"""Main devant la bouche (bâillement caché) et lunettes de soleil."""
import numpy as np
import pytest

from fatigue_guard.analyzer import SOMNOLENT, FatigueAnalyzer, NodDetector
from fatigue_guard.config import get_profile
from fatigue_guard.features import (EYE_CORNERS, LEFT_EYE_LOOP, RIGHT_EYE_LOOP, FaceMetrics)
from fatigue_guard.quality import SKIN_POINTS, QualityMonitor, eye_cover

FPS = 30
DT = 1.0 / FPS
JAW = 0.80                      # distance nez-menton de référence (relative)


class Sim:
    def __init__(self, profile="bureau"):
        self.an = FatigueAnalyzer(get_profile(profile))
        self.t = 0.0
        self.alerts = []
        self.snap = None

    def run(self, seconds, eye=0.08, mouth=0.02, pitch=0.0, jaw=JAW, hidden=False, hand=None):
        """`pitch` et `eye` peuvent dépendre du temps écoulé (fonctions)."""
        for i in range(int(round(seconds * FPS))):
            s = i * DT
            m = FaceMetrics(eye_closed=eye(s) if callable(eye) else eye, mouth_open=mouth,
                            pitch=pitch(s) if callable(pitch) else pitch, yaw=0.0, roll=0.0,
                            distance_cm=60.0, jaw=jaw, eyes_hidden=hidden, hand_mouth=hand)
            self.snap = self.an.update(self.t, m, 1)
            self.alerts.extend(self.snap.alerts)
            self.t += DT
        return self.snap

    def kinds(self):
        return {a.kind for a in self.alerts}

    def calibrate(self, **kw):
        self.run(6, **kw)
        assert self.an.calibrated
        return self


# ---------------------------------------------------------- bâillement caché
def test_covered_yawn_is_counted():
    sim = Sim().calibrate()
    sim.run(3.0, hand=False)
    sim.run(3.0, hand=True, jaw=JAW * 1.3)          # mâchoire ouverte derrière la main
    sim.run(2.0, hand=False)
    assert sim.an.total_yawns == 1
    assert not sim.snap.hand_mouth


def test_covered_yawn_with_squinting_eyes_is_counted():
    sim = Sim().calibrate()
    sim.run(1.0, hand=True)
    sim.run(1.5, hand=True, eye=0.9)               # yeux plissés pendant le bâillement
    sim.run(0.5, hand=True)
    sim.run(2.0, hand=False)
    assert sim.an.total_yawns == 1


@pytest.mark.parametrize("seconds, jaw", [(3.0, JAW),          # main posée, rien ne bouge
                                          (0.8, JAW * 1.3),    # toux, éternuement : trop bref
                                          (15.0, JAW * 1.3)])  # main sur la bouche en réfléchissant
def test_hand_on_mouth_without_yawn_shape_is_not_counted(seconds, jaw):
    sim = Sim().calibrate()
    sim.run(seconds, hand=True, jaw=jaw)
    sim.run(2.0, hand=False)
    assert sim.an.total_yawns == 0


def test_visible_yawn_behind_hand_is_counted_once():
    sim = Sim().calibrate()
    sim.run(3.0, hand=True, mouth=0.6)             # bouche encore lisible entre les doigts
    sim.run(2.0, hand=False)
    assert sim.an.total_yawns == 1


def test_hand_not_searched_changes_nothing():
    sim = Sim().calibrate()
    sim.run(3.0, hand=None, jaw=JAW * 1.3)
    sim.run(2.0, hand=None)
    assert sim.an.total_yawns == 0


def test_hand_covers_geometry():
    from fatigue_guard.objects import hand_covers

    hand = np.array([[100, 100], [200, 100], [200, 200], [100, 200], [150, 150]], float)
    face_w = 300.0
    assert hand_covers(hand, np.array([150.0, 150.0]), face_w)      # bouche au milieu de la main
    assert not hand_covers(hand, np.array([150.0, 210.0]), face_w)  # juste en dessous
    assert not hand_covers(hand, np.array([195.0, 150.0]), face_w)  # au bord : pas franchement


def test_real_hand_model_sees_no_hand_on_a_blank_image():
    from fatigue_guard.objects import HandDetector

    face = np.zeros((478, 3))
    face[:, :2] = 0.5
    face[234, 0], face[454, 0] = 0.3, 0.7
    det = HandDetector()
    try:
        assert det.covers_mouth(np.full((480, 640, 3), 128, np.uint8), face) is False
    finally:
        det.close()


# ---------------------------------------------------------- lunettes de soleil
W, H = 640, 480


def synthetic_face(eyes: str) -> tuple[np.ndarray, np.ndarray]:
    """Visage gris uni (peau 170) ; `eyes` : open | closed | sunglasses."""
    gray = np.full((H, W), 170, np.uint8)
    lm = np.zeros((478, 3))
    lm[:, :2] = 0.5
    centers = {"right": (250, 220), "left": (390, 220)}
    for (side, (cx, cy)), loop, (a, b) in zip(centers.items(), (RIGHT_EYE_LOOP, LEFT_EYE_LOOP),
                                              EYE_CORNERS):
        for i, k in enumerate(loop):
            ang = 2 * np.pi * i / len(loop)
            lm[k, :2] = ((cx + 30 * np.cos(ang)) / W, (cy + 12 * np.sin(ang)) / H)
        lm[a, :2] = (cx - 30) / W, cy / H
        lm[b, :2] = (cx + 30) / W, cy / H
        if eyes == "open":
            gray[cy - 12:cy + 12, cx - 28:cx + 28] = 235        # blanc de l'œil
            gray[cy - 11:cy + 11, cx - 10:cx + 10] = 60         # iris
            gray[cy - 4:cy + 4, cx - 4:cx + 4] = 15             # pupille
        elif eyes == "closed":
            gray[cy + 2:cy + 5, cx - 28:cx + 28] = 50           # ligne des cils
        else:
            gray[cy - 30:cy + 30, cx - 45:cx + 45] = 35         # verre teinté
            gray[cy - 20:cy - 16, cx - 20:cx - 5] = 60          # léger reflet
    for k, (x, y) in zip(SKIN_POINTS, ((260, 320), (380, 320), (320, 130))):
        lm[k, :2] = x / W, y / H
    return gray, lm


def is_sunglasses(cover):
    from fatigue_guard.quality import SUN_LEVEL, SUN_SPREAD

    return cover[0] < SUN_LEVEL[0] and cover[1] < SUN_SPREAD[0]


@pytest.mark.parametrize("eyes, expected", [("open", False), ("closed", False),
                                            ("sunglasses", True)])
def test_eye_cover_tells_sunglasses_from_eyes(eyes, expected):
    gray, lm = synthetic_face(eyes)
    assert is_sunglasses(eye_cover(gray, lm)) is expected


def test_eye_cover_gives_no_verdict_in_the_dark():
    gray, lm = synthetic_face("sunglasses")
    assert eye_cover((gray * 0.15).astype(np.uint8), lm) is None


def test_quality_monitor_raises_and_clears_sunglasses():
    q = QualityMonitor()
    sun, _ = synthetic_face("sunglasses")
    eyes, lm = synthetic_face("open")
    t = 0.0
    while t < 2.6:
        q.update(t, sun, lm, 30.0)
        t += 0.5
    assert q.sunglasses and q.issue.code == "sunglasses"
    while t < 5.2:
        q.update(t, eyes, lm, 30.0)
        t += 0.5
    assert not q.sunglasses


# ------------------------------------------ analyse quand les yeux sont cachés
def test_sunglasses_mute_eye_rules_and_statistics():
    sim = Sim().calibrate()
    snap = sim.run(20, hidden=True, eye=0.9)        # lecture absurde derrière les verres
    assert snap.eyes_hidden
    assert "microsleep" not in sim.kinds()
    assert snap.perclos == 0.0
    assert snap.state != SOMNOLENT


def test_putting_sunglasses_on_never_cuts_a_running_microsleep_alarm():
    sim = Sim().calibrate()
    sim.run(1.0, eye=0.9)
    sim.run(2.0, eye=0.9, hidden=True)              # la mesure « lunettes » arrive pendant
    assert "microsleep" in sim.kinds()
    assert sim.snap.state == SOMNOLENT and not sim.snap.eyes_hidden


def test_eye_reference_is_retaken_after_removing_sunglasses():
    """Calibré derrière des lunettes (yeux lus à 0,5) : la référence est reprise ensuite."""
    sim = Sim()
    sim.calibrate(hidden=True, eye=0.5)
    sim.run(5, hidden=True, eye=0.5)
    snap = sim.run(2, eye=0.08)                     # lunettes retirées : reprise en cours
    assert snap.eyes_hidden
    sim.run(2, eye=0.08)
    assert not sim.snap.eyes_hidden
    assert sim.an.base_eye == pytest.approx(0.08)
    sim.run(2.0, eye=0.9)                           # et les yeux fermés sont de nouveau vus
    assert "microsleep" in sim.kinds()


def test_posture_still_alarms_behind_sunglasses():
    sim = Sim("conduite").calibrate()
    sim.run(1.0, hidden=True)
    sim.run(8.0, hidden=True, pitch=-35)            # tête basculée en arrière, immobile
    assert "sleep_posture" in sim.kinds()


# ------------------------------------------------ hochements sans voir les yeux
def blind_nod(fall_s, rise_s, depth=24.0):
    det = NodDetector()
    t, hits = 0.0, 0
    for _ in range(int(2.5 * FPS)):                 # repos
        hits += det.update(t, 0.0, None)
        t += DT
    n_fall, n_rise = int(fall_s * FPS), int(rise_s * FPS)
    for i in range(n_fall):
        hits += det.update(t, depth * (i + 1) / n_fall, None)
        t += DT
    for _ in range(int(0.2 * FPS)):
        hits += det.update(t, depth, None)
        t += DT
    for i in range(n_rise + int(FPS)):
        hits += det.update(t, depth * max(0.0, 1 - (i + 1) / n_rise), None)
        t += DT
    return hits


def test_blind_nod_needs_a_snap_back():
    assert blind_nod(fall_s=0.9, rise_s=0.25) == 1          # chute, puis sursaut
    assert blind_nod(fall_s=0.35, rise_s=0.35) == 0         # coup d'œil au tableau de bord
    assert blind_nod(fall_s=0.9, rise_s=0.25, depth=12) == 0  # trop faible sans les yeux


# ------------------------------------------------------------ test guidé
def test_guided_test_handles_forbidden_and_optional_steps():
    from fatigue_guard.evaluation import STEPS, summarize

    def rows(step, alerts):
        return [{"t": 0.0, "step": step, "phase": "hold", "face": 1, "alerts": alerts}]

    keys = {s.key for s in STEPS}
    assert {"baillement_cache", "main_menton", "lunettes"} <= keys
    out = {s["step"]: s for s in summarize(
        rows("main_menton", "hand_mouth_seen|yawn_counted") + rows("lunettes", ""))}
    assert not out["main_menton"]["detected"]       # un bâillement compté en réfléchissant
    assert not out["lunettes"]["detected"] and out["lunettes"]["optional"]
