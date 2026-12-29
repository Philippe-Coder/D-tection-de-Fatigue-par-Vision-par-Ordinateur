"""Alerte de qualité d'image et graphiques de l'historique (sans caméra)."""
import os
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from fatigue_guard import quality, storage
from fatigue_guard.quality import ISSUES, QualityMonitor, measure

H, W = 480, 640


def face_landmarks(x0=0.38, x1=0.62, y0=0.25, y1=0.75) -> np.ndarray:
    """Nuage de points synthétique occupant le cadre du visage."""
    xs, ys = np.meshgrid(np.linspace(x0, x1, 22), np.linspace(y0, y1, 22))
    return np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1).astype(np.float32)


def frame(face=120, background=120, sharp=True, lm=None, noise=0.0, seed=0) -> np.ndarray:
    """Image en niveaux de gris : un visage (traits nets ou flous) sur un fond uni.

    Les traits sont des détails de quelques pixels, comme un vrai visage ;
    `noise` ajoute le bruit d'une caméra qui amplifie faute de lumière.
    """
    img = np.full((H, W), background, np.float32)
    lm = face_landmarks() if lm is None else lm
    x0, x1 = int(lm[:, 0].min() * W), int(lm[:, 0].max() * W)
    y0, y1 = int(lm[:, 1].min() * H), int(lm[:, 1].max() * H)
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.normal(0, 60, (y1 - y0, x1 - x0)).astype(np.float32), (0, 0), 1.5)
    tex = face + tex
    if not sharp:
        tex = cv2.GaussianBlur(tex, (0, 0), 6)
    img[y0:y1, x0:x1] = tex
    if noise:
        img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def run(monitor, seconds, img, lm, fps=25.0, t0=0.0):
    t = t0
    while t <= t0 + seconds:
        monitor.update(t, img, lm, fps)
        t += 0.5
    return t


# ------------------------------------------------------------------ mesures
def test_measure_separates_face_and_background():
    m = measure(frame(face=100, background=200), face_landmarks())
    assert m["face"] and abs(m["face_light"] - 100) < 5
    assert abs(m["background"] - 200) < 2
    assert abs(m["width"] - 0.24) < 0.01


def test_sharpness_detects_blur_and_is_not_fooled_by_noise():
    lm = face_landmarks()
    sharp = measure(frame(sharp=True), lm)["sharpness"]
    blurred = measure(frame(sharp=False), lm)["sharpness"]
    noisy = measure(frame(sharp=True, noise=12), lm)["sharpness"]
    assert blurred < 0.75 * sharp
    # L'ancienne mesure (variance du laplacien) montait avec le bruit : une image
    # floue et bruitée passait pour nette. La nouvelle reste stable.
    assert abs(noisy - sharp) < 0.25 * sharp


def test_noise_is_measured_the_same_for_any_skin_tone():
    lm = face_landmarks()
    light_skin = measure(frame(face=170), lm)["noise"]
    dark_skin = measure(frame(face=60), lm)["noise"]
    assert light_skin < 1.5 and dark_skin < 1.5
    assert measure(frame(face=60, noise=10), lm)["noise"] > quality.NOISE_DARK[0]


# ------------------------------------------------------------------ moniteur
def test_good_image_has_no_issue():
    q = QualityMonitor()
    run(q, 10, frame(), face_landmarks())
    assert q.issue is None


def test_well_lit_dark_skin_is_never_flagged():
    """Biais corrigé : visage à peau foncée bien éclairé, seul ou devant un mur clair."""
    lm = face_landmarks()
    for background in (90, 230):
        q = QualityMonitor()
        run(q, 15, frame(face=60, background=background), lm)
        assert q.issue is None, background
        assert not q.denoise and not q.degraded


def test_dark_room_is_reported_only_when_it_lasts():
    q = QualityMonitor()
    lm = face_landmarks()
    dark = frame(face=50, background=40, noise=10)      # gain élevé : image bruitée
    run(q, 5.0, dark, lm)
    assert q.issue is None                      # moins de 6 s : pas encore signalé
    assert q.denoise                            # mais l'image est déjà débruitée
    run(q, 1.5, dark, lm, t0=5.5)
    assert q.issue.code == "dark"
    assert "lumière" in q.issue.advice and q.degraded


def test_issue_clears_with_hysteresis():
    q = QualityMonitor()
    lm = face_landmarks()
    t = run(q, 7, frame(face=50, background=40, noise=10), lm)
    assert q.issue.code == "dark"
    t = run(q, 5, frame(face=50, background=40, noise=5.5), lm, t0=t)   # entre les deux seuils
    assert q.issue.code == "dark"
    run(q, 3.5, frame(face=110, background=110), lm, t0=t)
    assert q.issue is None


def test_darkening_is_judged_against_the_persons_own_face():
    """Sans bruit (caméra qui lisse l'image), un visage qui s'assombrit nettement est signalé."""
    q = QualityMonitor()
    lm = face_landmarks()
    t = run(q, 10, frame(face=120, background=100), lm)          # repère : visage habituel
    run(q, 7, frame(face=40, background=35), lm, t0=t)
    assert q.issue is not None and q.issue.code == "dark"


def test_backlight_needs_a_face_darker_than_usual():
    lm = face_landmarks()
    q = QualityMonitor()
    t = run(q, 10, frame(face=120, background=120), lm)          # repère
    run(q, 7, frame(face=45, background=235), lm, t0=t)          # fenêtre derrière soi
    assert q.issue is not None and q.issue.code == "backlight"
    q = QualityMonitor()                                         # sans repère : cas extrême
    run(q, 7, frame(face=20, background=240), lm)
    assert q.issue is not None and q.issue.code == "backlight"


def test_overexposure_far_blur_and_slow_camera():
    lm = face_landmarks()
    cases = {
        "bright": (frame(face=250, background=200), lm, 25.0),
        "far": (frame(lm=face_landmarks(0.47, 0.53, 0.42, 0.58)),
                face_landmarks(0.47, 0.53, 0.42, 0.58), 25.0),
        "slow": (frame(), lm, 5.0),
    }
    for code, (img, points, fps) in cases.items():
        q = QualityMonitor()
        run(q, 7, img, points, fps=fps)
        assert q.issue is not None and q.issue.code == code, code
    # Flou : par rapport à la netteté habituelle de la personne.
    q = QualityMonitor()
    t = run(q, 10, frame(), lm)
    run(q, 7, frame(sharp=False), lm, t0=t)
    assert q.issue is not None and q.issue.code == "blurry" and q.degraded


def test_without_face_only_darkness_is_judged():
    q = QualityMonitor()
    run(q, 7, np.full((H, W), 20, np.uint8), None)
    assert q.issue.code == "dark"               # trop sombre pour trouver le visage
    q = QualityMonitor()
    run(q, 7, np.full((H, W), 120, np.uint8), None)
    assert q.issue is None                      # simple absence : géré par l'analyse


def test_most_important_issue_wins():
    q = QualityMonitor()
    run(q, 7, frame(face=50, background=40, noise=10), face_landmarks(), fps=5.0)
    assert q.active == {"dark", "slow"}
    assert q.issue.code == "dark"


def test_every_issue_has_title_advice_and_known_icon():
    from fatigue_guard.ui.theme import GLYPHS

    for issue in ISSUES.values():
        assert issue.title and issue.advice.endswith(".")
        assert issue.icon in GLYPHS


def test_engine_reports_dark_room_with_a_fake_camera(monkeypatch):
    """Moteur complet (MediaPipe compris) alimenté par une fausse caméra très sombre."""
    import time

    from fatigue_guard import engine as engine_mod
    from fatigue_guard import quality

    class DarkCamera:
        def read(self):
            time.sleep(0.02)
            return True, np.full((H, W, 3), 15, np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(engine_mod, "open_camera", lambda index: DarkCamera())
    monkeypatch.setattr(quality.QualityMonitor, "RAISE_S", 1.0)
    eng = engine_mod.Engine("bureau", sound_enabled=False, record=False, use_cnn=False)
    eng.start()
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and eng.status().get("quality") != "dark":
            time.sleep(0.2)
        status = eng.status()
    finally:
        eng.stop()
    assert status["quality"] == "dark"
    assert status["quality_message"].startswith("Image trop sombre")
    assert eng.latest.quality == "dark"


# ------------------------------------------------------------------ historique
NOW = datetime(2026, 12, 2, 18, 0).timestamp()


def add_session(db, days_ago, hour, duration, vigilance, alarms=0, events=()):
    started = (datetime.fromtimestamp(NOW) - timedelta(days=days_ago)).replace(
        hour=hour, minute=0).timestamp()
    with storage._connect(db) as conn:
        cur = conn.execute(
            "INSERT INTO sessions (started, ended, profile, duration_s, avg_vigilance, alarms) "
            "VALUES (?, ?, 'bureau', ?, ?, ?)",
            (started, started + duration, duration, vigilance, alarms))
        for offset_h, kind in events:
            conn.execute("INSERT INTO events (session_id, t, kind, level, message) "
                         "VALUES (?, ?, ?, 'warn', '')",
                         (cur.lastrowid, started + offset_h * 3600, kind))


def test_daily_summary_weights_by_duration_and_keeps_empty_days(tmp_path):
    db = tmp_path / "h.db"
    add_session(db, 0, 9, 3600, 90)
    add_session(db, 0, 14, 1200, 50, alarms=2)
    add_session(db, 2, 10, 600, 70)
    add_session(db, 20, 10, 600, 10)            # hors de la période de 7 jours
    days = storage.daily_summary(7, db, NOW)
    assert len(days) == 7
    assert days[-1]["day"] == datetime.fromtimestamp(NOW).date()
    today = days[-1]
    assert today["sessions"] == 2 and today["alarms"] == 2
    assert today["vigilance"] == pytest.approx((90 * 3600 + 50 * 1200) / 4800)
    assert days[-3]["vigilance"] == pytest.approx(70)
    assert days[-2]["vigilance"] is None        # jour sans session : pas un zéro


def test_fatigue_by_hour_counts_only_fatigue_alerts(tmp_path):
    db = tmp_path / "h.db"
    add_session(db, 1, 14, 3600, 60,
                events=[(0.1, "yawn"), (0.5, "microsleep"), (0.7, "look_away"), (1.2, "drowsy")])
    hours = storage.fatigue_by_hour(7, db, NOW)
    assert hours[14] == 2 and hours[15] == 1    # la distraction n'est pas comptée
    assert sum(hours) == 3


def test_chart_helpers_summaries():
    from fatigue_guard.ui.pages import count_ticks, daily_points, hourly_points

    days = storage.daily_summary(3, ":memory:", NOW)
    days[0]["vigilance"], days[0]["duration_s"] = 62.0, 600
    days[2]["vigilance"], days[2]["duration_s"] = 88.0, 1200
    points, low, note = daily_points(days)
    assert low == 0 and "62 %" in note
    assert points[1]["value"] is None and "Aucune session" in points[1]["tip"]

    hours = [0] * 24
    hours[14], hours[9] = 4, 1
    points, peak, note = hourly_points(hours)
    assert peak == 14 and "14 h" in note
    assert points[3]["value"] is None
    assert count_ticks(4) == [(0, "0"), (2, "2"), (4, "4")]
    assert count_ticks(13)[-1] == (20, "20")


# ------------------------------------------------------------------ interface
@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard.ui.window import create_app

    return create_app()


def test_history_page_draws_charts_for_selected_period(qapp, tmp_path, monkeypatch):
    from fatigue_guard.ui.pages import HistoryPage

    db = tmp_path / "h.db"
    monkeypatch.setattr(storage, "DB_PATH", db)
    now = datetime.now().timestamp()
    # Session d'aujourd'hui, même si le test tourne juste après minuit.
    midnight = datetime.combine(datetime.now().date(), datetime.min.time()).timestamp()
    started = max(now - 3600, midnight + 1)
    with storage._connect(db) as conn:
        conn.execute("INSERT INTO sessions (started, ended, profile, duration_s, avg_vigilance) "
                     "VALUES (?, ?, 'bureau', 900, 75)", (started, now))
        conn.execute("INSERT INTO events (session_id, t, kind, level, message) "
                     "VALUES (1, ?, 'yawn', 'warn', '')", ((started + now) / 2,))
    page = HistoryPage()
    page.resize(1000, 600)
    page.refresh()
    assert len(page.daily_chart._points) == 30
    assert page.daily_chart._points[-1]["value"] == pytest.approx(75)
    assert sum(p["value"] or 0 for p in page.hourly_chart._points) == 1
    assert page.table.rowCount() == 1
    page.period.changed.emit(7)
    assert len(page.daily_chart._points) == 7
    page.view.changed.emit("sessions")
    assert page.stack.currentIndex() == 1
    page.grab()                                 # le dessin ne doit pas planter


def test_column_chart_keyboard_navigation(qapp):
    from PySide6 import QtCore, QtGui

    from fatigue_guard.ui.widgets import ColumnChart

    chart = ColumnChart("vide")
    chart.resize(400, 200)
    chart.set_data([{"label": str(i), "value": i or None, "tip": f"j{i}", "text": str(i)}
                    for i in range(5)], [(0, "0"), (4, "4")], highlight=4)
    for key in (QtCore.Qt.Key_End, QtCore.Qt.Key_Left, QtCore.Qt.Key_Left):
        chart.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, QtCore.Qt.NoModifier))
    assert chart._hover == 2
    chart.grab()


def test_home_quality_banner_shows_hides_and_respects_dismissal(qapp):
    from fatigue_guard.ui.pages import HomePage

    home = HomePage()
    home.show()
    home.set_quality(ISSUES["dark"])
    assert home.quality_banner.isVisible()
    assert "trop sombre" in home.quality_banner.text.text()
    home.quality_banner._dismiss()               # l'utilisateur ferme le message
    home.set_quality(None)
    home.set_quality(ISSUES["dark"])
    assert not home.quality_banner.isVisible()   # même problème : on ne réinsiste pas
    home.set_quality(ISSUES["far"])
    assert home.quality_banner.isVisible()       # un autre problème est signalé
    home.reset_quality()
    assert not home.quality_banner.isVisible()
    home.close()
