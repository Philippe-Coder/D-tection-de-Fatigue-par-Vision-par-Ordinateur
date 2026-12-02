"""Tests des réglages, des sons et de l'interface (hors écran, sans caméra)."""
import json
import os
import wave

import pytest

from fatigue_guard import alerts
from fatigue_guard import settings as store
from fatigue_guard.analyzer import ABSENT, ATTENTIF, CALIBRATION, SOMNOLENT, Alert, Snapshot


# ------------------------------------------------------------------ réglages
def test_settings_roundtrip(tmp_path):
    path = tmp_path / "settings.json"
    s = store.Settings(profile="conduite", camera=1, volume="fort", show_video=False,
                       mini_pos=[100, 200])
    store.save(s, path)
    loaded = store.load(path)
    assert loaded == s


def test_settings_missing_or_corrupt_file_gives_defaults(tmp_path):
    assert store.load(tmp_path / "absent.json") == store.Settings()
    bad = tmp_path / "bad.json"
    bad.write_text("{ pas du json", encoding="utf-8")
    assert store.load(bad) == store.Settings()
    bad.write_text("[1, 2]", encoding="utf-8")
    assert store.load(bad) == store.Settings()


def test_settings_invalid_values_fall_back_individually(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "profile": "inconnu", "camera": -3, "volume": "assourdissant", "sound": "oui",
        "notify": "alarmes", "pause_min": 10, "mini_pos": [1, "x"], "champ_futur": 42,
    }), encoding="utf-8")
    s = store.load(path)
    defaults = store.Settings()
    assert s.profile == defaults.profile
    assert s.camera == defaults.camera
    assert s.volume == defaults.volume
    assert s.sound is defaults.sound
    assert s.mini_pos is None
    # Les valeurs valides sont conservées.
    assert s.notify == "alarmes"
    assert s.pause_min == 10


# ------------------------------------------------------------------ sons
def test_volume_changes_sound_amplitude(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "SOUND_DIR", tmp_path)

    def peak(level, volume):
        with wave.open(str(alerts.sound_path(level, volume))) as w:
            import numpy as np

            return int(np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2")).max())

    assert peak("warn", "faible") < peak("warn", "normal") < peak("warn", "fort")
    # La sirène d'escalade ignore le volume : elle doit réveiller.
    assert peak("siren", "faible") == peak("siren", "fort")


def test_loop_and_stop_never_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "SOUND_DIR", tmp_path)
    played = []
    if os.name == "nt":
        import winsound

        monkeypatch.setattr(winsound, "PlaySound", lambda *a: played.append(a))
    alerts.loop("alarm", "normal")
    assert alerts.looping()
    alerts.play("warn")  # ignoré : l'alarme en boucle est prioritaire
    alerts.stop()
    assert not alerts.looping()
    alerts.stop()  # deux fois : sans effet
    if os.name == "nt":
        assert len(played) == 2  # boucle puis arrêt, pas le son « warn »


# ------------------------------------------------------------------ interface
pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard.ui.window import create_app

    return create_app()


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    from fatigue_guard.ui import window as win_mod

    monkeypatch.setattr(store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(alerts, "loop", lambda *a, **k: None)
    w = win_mod.MainWindow(store.Settings(), port=8792, persist=True)
    yield w
    w.alarm.dismiss()
    w.engine.stop(wait=True)
    w.server.stop()
    w.mini.hide()
    w.tray.hide()
    w.deleteLater()


def test_describe_speaks_plainly():
    from fatigue_guard.ui.window import describe

    calib = describe(Snapshot(state=CALIBRATION, calibration=0.4), "Profil X")
    assert calib["calibrating"] and calib["score"] is None and "40 %" in calib["sentence"]
    ok = describe(Snapshot(state=ATTENTIF, state_label="Attentif", vigilance=91,
                           session_s=125), "Profil X")
    assert ok["score"] == 91 and ok["title"] == "Vous êtes attentif"
    assert ok["meta"] == "Session 2 min 05 · Profil X"
    away = describe(Snapshot(state=ABSENT, state_label="Absent"), "Profil X")
    assert away["score"] is None  # pas de score inventé quand le visage est absent
    asleep = describe(Snapshot(state=SOMNOLENT, state_label="Somnolence",
                               reason="Yeux fermés 2 s"), "Profil X")
    assert asleep["sentence"] == "Yeux fermés 2 s"


def test_settings_page_changes_are_applied_and_saved(window):
    page = window.settings_page
    page.profile.setCurrentIndex(page.profile.findData("etude"))
    page.volume.setCurrentIndex(page.volume.findData("fort"))
    page.sound.setChecked(False)
    assert window.engine.profile.key == "etude"
    assert window.engine.volume == "fort"
    assert window.engine.sound_enabled is False
    saved = store.load()
    assert (saved.profile, saved.volume, saved.sound) == ("etude", "fort", False)


def test_discreet_mode_from_home_syncs_settings(window):
    window.home.video_btn.click()
    assert window.settings.show_video is False
    assert window.settings_page.show_video.isChecked() is False
    assert store.load().show_video is False


def test_sleep_alarm_opens_fullscreen_overlay_and_ack_closes_it(window):
    window._add_alert(Alert("microsleep", "alarm", "Yeux fermés depuis 2.0 s"))
    assert window.alarm.isVisible()
    assert "2.0 s" in window.alarm.message.text()
    window.alarm.ack_btn.click()
    assert not window.alarm.isVisible()


def test_distraction_alarm_does_not_cover_the_screen(window):
    window._add_alert(Alert("look_away", "alarm", "Regard détourné"))
    assert not window.alarm.isVisible()


def test_fullscreen_alarm_can_be_disabled(window):
    window._setting_changed("fullscreen_alarm", False)
    window._add_alert(Alert("sleep_posture", "alarm", "Tête en arrière"))
    assert not window.alarm.isVisible()


def test_pause_from_alarm_then_resume(window, monkeypatch):
    started = []
    monkeypatch.setattr(window.engine, "start", lambda: started.append(True))
    window._add_alert(Alert("drowsy", "alarm", "Somnolence"))
    window.alarm.pause_btn.click()
    assert not window.alarm.isVisible()
    assert window._paused_until is not None
    assert window._resume_timer.isActive()
    assert window.status()["paused_until"] == window._paused_until
    assert window.home.title.text() == "En pause"
    window.home.start_btn.click()  # « Reprendre maintenant »
    assert started and window._paused_until is None
    assert not window._resume_timer.isActive()


def test_mini_window_toggle_is_remembered(window):
    window.home.mini_btn.click()
    assert window.mini.isVisible() and window.settings.mini_window
    window.mini._close()
    assert not window.mini.isVisible()
    assert store.load().mini_window is False
    assert window.tray_mini.isChecked() is False
