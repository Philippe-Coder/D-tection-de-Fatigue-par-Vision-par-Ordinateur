"""Apprentissage par vos retours (niveau 2) : modèles, stockage, analyseur, interface."""
import os
import sqlite3
from contextlib import closing

import pytest

from fatigue_guard import storage
from fatigue_guard.analyzer import Alert, FatigueAnalyzer
from fatigue_guard.config import get_profile
from fatigue_guard.features import FaceMetrics
from fatigue_guard.learning import feedback as fb
from fatigue_guard.learning import tuning

FPS = 30


def rec(kind, verdict, profile="bureau", **data):
    return {"profile": profile, "kind": kind, "verdict": "true" if verdict else "false",
            "data": data}


def head_away(yaw, verdict, profile="bureau"):
    return rec("look_away", verdict, profile, yaw=yaw, gaze=0.1, by="head")


BASES = tuning.bases("bureau")   # look_away_angle = 28°


# ------------------------------------------------------------------ modèles
def test_false_alarms_just_above_the_threshold_relax_the_angle():
    # Fausses alertes vers 30-33°, justes au-delà de 40° : la limite recule.
    records = ([head_away(y, False) for y in (29, 30, 31, 32, 33, 31)]
               + [head_away(y, True) for y in (42, 45, 50, 48)])
    t = fb.compute_tuning("bureau", records, BASES)
    m = t["look_away_angle"]
    assert 1.15 < m <= fb.KNOBS["look_away_angle"].max_relax
    assert 28 * m > 33          # les angles signalés « faux » ne déclenchent plus


def test_alerts_judged_right_keep_the_factory_threshold():
    records = [head_away(y, True) for y in (29, 31, 33, 36, 40, 45)]
    assert fb.compute_tuning("bureau", records, BASES) == {}


def test_nothing_moves_before_enough_feedback():
    records = [head_away(y, False) for y in range(29, 29 + fb.MIN_FEEDBACK - 1)]
    assert fb.compute_tuning("bureau", records, BASES) == {}


def test_relaxation_is_capped_even_if_everything_is_false():
    records = [head_away(y, False) for y in range(29, 89, 3)]
    m = fb.compute_tuning("bureau", records, BASES)["look_away_angle"]
    assert m == pytest.approx(fb.KNOBS["look_away_angle"].max_relax, abs=1e-3)


def test_confidence_grows_with_the_number_of_answers():
    few = [rec("phone", False, phone_s=20) for _ in range(fb.MIN_FEEDBACK)]
    many = few * 3
    m_few = fb.compute_tuning("bureau", few, BASES)["phone_delay"]
    m_many = fb.compute_tuning("bureau", many, BASES)["phone_delay"]
    assert 1.0 < m_few < m_many <= fb.KNOBS["phone_delay"].max_relax


def test_mixed_delay_feedback_barely_moves():
    records = [rec("absent", v) for v in (True, False, True, False, True, False)]
    assert fb.compute_tuning("bureau", records, BASES).get("absent_delay", 1.0) < 1.05


@pytest.mark.parametrize("profile", fb.LOCKED_PROFILES)
def test_driving_and_exam_profiles_never_change(profile):
    records = [head_away(y, False, profile) for y in range(25, 60, 2)]
    assert fb.compute_tuning(profile, records, tuning.bases(profile)) == {}


@pytest.mark.parametrize("kind", fb.SLEEP_KINDS)
def test_sleep_alarms_are_never_relaxed(kind):
    records = [rec(kind, False, closed_s=2.0) for _ in range(20)]
    assert fb.knob_for(kind, {}) is None
    assert fb.compute_tuning("bureau", records, BASES) == {}


def test_gaze_and_head_feedback_tune_separate_knobs():
    gaze = [rec("look_away", False, yaw=5, gaze=g, by="gaze")
            for g in (0.62, 0.65, 0.66, 0.68, 0.7, 0.64)]
    t = fb.compute_tuning("bureau", gaze, BASES)
    assert "gaze_away" in t and "look_away_angle" not in t


def test_other_profiles_feedback_is_ignored():
    records = [head_away(y, False, "etude") for y in range(29, 40)]
    assert fb.compute_tuning("bureau", records, BASES) == {}


def test_fatigue_gain_only_makes_the_score_more_sensitive():
    assert fb.fatigue_gain([]) == 1.0
    sleepy_low = [{"kss": 8, "max_fatigue": 30.0}] * 3
    assert fb.fatigue_gain(sleepy_low) == fb.FATIGUE_GAIN_MAX         # 65/30, plafonné
    sleepy_ok = [{"kss": 7, "max_fatigue": 70.0}] * 3
    assert fb.fatigue_gain(sleepy_ok) == 1.0                          # jamais < 1
    awake = [{"kss": 2, "max_fatigue": 80.0}] * 10
    assert fb.fatigue_gain(awake) == 1.0                              # se dire éveillé ne désensibilise pas
    assert fb.fatigue_gain(sleepy_low[:2]) == 1.0                     # pas assez de ressentis


# ------------------------------------------------------------------ stockage
def test_feedback_and_reports_roundtrip(tmp_path):
    db = tmp_path / "h.db"
    assert storage.add_feedback("bureau", "look_away", "warn", False,
                                {"yaw": 31.0, "by": "head"}, path=db)
    records = storage.feedback_records(db)
    assert records[0]["verdict"] == "false" and records[0]["data"]["yaw"] == 31.0

    class An:
        present_s = distracted_s = mean_vigilance = min_vigilance = 0.0
        total_blinks = total_yawns = total_alarms = 0
        max_fatigue = 42.0

    r = storage.SessionRecorder("bureau", path=db)
    r.close(An(), 900)
    assert r.last_session_id is not None
    assert storage.add_self_report(r.last_session_id, 8, path=db)
    reports = storage.self_reports(db)
    assert reports == [{"session_id": r.last_session_id, "kss": 8, "max_fatigue": 42.0,
                        "profile": "bureau"}]

    storage.clear_learning(db)
    assert storage.feedback_records(db) == [] and storage.self_reports(db) == []
    assert storage.recent_sessions(path=db)        # l'historique est conservé


def test_old_database_is_migrated(tmp_path):
    db = tmp_path / "old.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, started REAL, ended REAL,"
                     " profile TEXT, duration_s REAL, present_s REAL, distracted_s REAL,"
                     " avg_vigilance REAL, min_vigilance REAL, blinks INTEGER, yawns INTEGER,"
                     " alarms INTEGER)")
        conn.execute("INSERT INTO sessions (started, profile) VALUES (1, 'bureau')")
    assert storage.add_self_report(1, 9, path=db)
    assert storage.self_reports(db)[0]["max_fatigue"] is None


def test_describe_summarises_in_plain_french(tmp_path):
    db = tmp_path / "h.db"
    for y in (29, 30, 31, 32, 33, 31):
        storage.add_feedback("bureau", "look_away", "warn", False,
                             {"yaw": y, "by": "head"}, path=db)
    for y in (29, 30):
        storage.add_feedback("conduite", "look_away", "warn", False,
                             {"yaw": y, "by": "head"}, path=db)
    lines = tuning.describe(db)
    bureau = next(line for line in lines if "(bureau" in line.lower() or "bureau)" in line.lower())
    assert "28° →" in bureau and "6 retours" in bureau
    assert any("verrouillé" in line for line in lines)
    assert tuning.all_tunings(db)["bureau"]["look_away_angle"] > 1.0
    assert tuning.all_tunings(db)["conduite"] == {}


# ------------------------------------------------------------------ analyseur
def face(yaw=0.0):
    return FaceMetrics(eye_closed=0.08, mouth_open=0.02, pitch=0.0, yaw=yaw, roll=0.0,
                       gaze_h=0.0, distance_cm=60.0)


def run(an, t, seconds, yaw=0.0):
    kinds = []
    for _ in range(int(seconds * FPS)):
        kinds += [a for a in an.update(t, face(yaw), 1).alerts]
        t += 1 / FPS
    return t, kinds


@pytest.mark.parametrize("tuned, expected", [(None, True), ({"look_away_angle": 1.3}, False)])
def test_tuned_angle_changes_the_look_away_alert(tuned, expected):
    an = FatigueAnalyzer(get_profile("bureau"), tuned)
    t, _ = run(an, 0.0, 6)
    assert an.calibrated
    t, alerts = run(an, t, 10, yaw=33)
    away = [a for a in alerts if a.kind == "look_away"]
    assert bool(away) is expected
    if away:
        assert away[0].data == {"yaw": 33.0, "gaze": 0.0, "by": "head"}


def test_tuning_can_never_tighten_a_threshold():
    an = FatigueAnalyzer(get_profile("bureau"), {"look_away_angle": 0.5, "fatigue_gain": 0.2})
    assert an._tune("look_away_angle") == 1.0 and an._tune("fatigue_gain") == 1.0


# ------------------------------------------------------------------ interface
pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard.ui.window import create_app

    return create_app()


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    from fatigue_guard import alerts
    from fatigue_guard import settings as store
    from fatigue_guard.ui import window as win_mod

    monkeypatch.setattr(store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(alerts, "loop", lambda *a, **k: None)
    w = win_mod.MainWindow(store.Settings(), port=8793, persist=False)
    yield w
    w.alarm.dismiss()
    w.engine.stop(wait=True)
    w.server.stop()
    w.mini.hide()
    w.tray.hide()
    w.deleteLater()


def test_alert_feed_emits_feedback_and_marks(qapp):
    from fatigue_guard.ui.widgets import AlertFeed

    feed = AlertFeed(5, "rien")
    got = []
    feed.feedback.connect(lambda k, v: got.append((k, v)))
    feed.add("12:00:00", "Regard détourné", "#fff", key=7)
    feed.add("12:00:01", "Pause", "#fff")                  # sans clé : pas de boutons
    assert list(feed._asks) == [7]
    buttons = feed._asks[7].findChildren(__import__("PySide6").QtWidgets.QPushButton)
    buttons[0].click()
    assert got == [(7, False)]
    feed.mark(7, "Noté")
    assert 7 not in feed._asks
    feed.mark(7, "Noté")                                    # deux fois : sans effet


def test_window_records_feedback_and_retunes(window):
    keys = []
    window.home.feed.feedback.connect(lambda k, v: keys.append(k))
    for y in (29, 30, 31, 32, 33, 31):
        window._add_alert(Alert("look_away", "warn", "Regard détourné",
                                data={"yaw": y, "gaze": 0.1, "by": "head"}))
    assert len(window._feedback_items) == 6
    for key in list(window._feedback_items):
        window._on_feedback(key, False)
    assert len(storage.feedback_records()) == 6
    assert window.engine.tunings["bureau"]["look_away_angle"] > 1.0
    assert "28° →" in window.settings_page.learned.text()
    window._on_feedback(1, False)                           # déjà jugée : ignorée
    assert len(storage.feedback_records()) == 6

    window.settings_page.forget_requested.emit()
    assert storage.feedback_records() == []
    assert window.engine.tunings["bureau"] == {}


def test_breaks_and_disabled_learning_ask_nothing(window):
    window._add_alert(Alert("break", "info", "Pause des yeux"))
    assert window._feedback_items == {}
    window.settings_page.learn.setChecked(False)
    window._add_alert(Alert("look_away", "warn", "Regard détourné"))
    assert window._feedback_items == {}
    assert window.engine.tunings == {}


def test_false_sleep_alarm_is_noted_but_changes_nothing(window):
    window._add_alert(Alert("microsleep", "alarm", "Yeux fermés 2 s", data={"closed_s": 2.0}))
    assert window.alarm.isVisible() and window.alarm.false_btn.isVisibleTo(window.alarm)
    window.alarm.false_btn.click()
    assert not window.alarm.isVisible()
    records = storage.feedback_records()
    assert [(r["kind"], r["verdict"]) for r in records] == [("microsleep", "false")]
    assert window.engine.tunings["bureau"] == {}


def test_test_alarm_has_no_feedback_link(window):
    window._test_alarm()
    assert not window.alarm.false_btn.isVisibleTo(window.alarm)


def test_self_report_after_a_long_session(window):
    class An:
        present_s = distracted_s = mean_vigilance = min_vigilance = 0.0
        total_blinks = total_yawns = total_alarms = 0
        max_fatigue = 20.0

    r = storage.SessionRecorder("bureau")
    r.close(An(), 1200)
    window.engine.last_session_id, window.engine.last_session_s = r.last_session_id, 1200
    window.stop()
    assert window.home.report.isVisibleTo(window.home)
    window.home.report._answer(9)
    assert not window.home.report.isVisibleTo(window.home)
    assert storage.self_reports()[0]["kss"] == 9


def test_no_question_after_a_short_session(window):
    window.engine.last_session_id, window.engine.last_session_s = 1, 120
    window.stop()
    assert not window.home.report.isVisibleTo(window.home)
    assert window.engine.last_session_id is None
