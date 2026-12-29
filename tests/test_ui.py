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

    from fatigue_guard import storage

    monkeypatch.setattr(store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(alerts, "loop", lambda *a, **k: None)
    w = win_mod.MainWindow(store.Settings(), port=8792, persist=True)
    yield w
    from fatigue_guard.ui.theme import apply_theme

    apply_theme("sombre")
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


def test_alarm_overlay_paints_its_backdrop(window):
    """Le fond assombri et le halo rouge se dessinent (régression : exception au dessin)."""
    window._test_alarm()
    window.alarm.resize(800, 600)
    image = window.alarm.grab().toImage()
    corner = image.pixelColor(2, 2)
    assert corner.alpha() > 150 and corner.red() > corner.blue()   # sombre, teinté de rouge
    window.alarm.dismiss()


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


def test_theme_switch_restyles_everything_live(window, qapp):
    from fatigue_guard.ui import theme

    window._setting_changed("theme", "clair")
    assert theme.current_theme() == "clair"
    assert theme.PALETTES["clair"]["bg"] in qapp.styleSheet()
    tile = window.home.t_eyes
    tile.set("4 %", theme.WARN)
    assert theme.PALETTES["clair"]["warn"] in tile.value.styleSheet()
    window._setting_changed("theme", "sombre")
    # Le même widget a été recoloré sans être recréé.
    assert theme.PALETTES["sombre"]["warn"] in tile.value.styleSheet()
    assert store.load().theme == "sombre"


def test_light_palette_keeps_readable_contrast():
    from fatigue_guard.ui.theme import PALETTES

    def luminance(hex_color):
        rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def contrast(a, b):
        hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    for name, pal in PALETTES.items():
        for token in ("text", "muted", "ok", "warn", "danger", "accent"):
            assert contrast(pal[token], pal["card"]) >= 4.5, (name, token)


def test_image_check_reports_light_and_framing():
    import numpy as np

    from fatigue_guard.ui.onboarding import assess

    def face(cx, cy, width):
        xs = np.linspace(cx - width / 2, cx + width / 2, 20)
        ys = np.linspace(cy - width * 0.6, cy + width * 0.6, 20)
        return np.stack([xs, ys, np.zeros(20)], axis=1)

    shape = (480, 640, 3)
    lit = np.full((480, 640), 140, np.uint8)
    dark = np.full((480, 640), 35, np.uint8)
    assert assess(shape, None, lit)["face"] is False
    assert assess(shape, face(0.5, 0.5, 0.3), lit) == {
        "face": True, "light": "ok", "framing": "ok", "brightness": 140.0}
    assert assess(shape, face(0.5, 0.5, 0.3), dark)["light"] == "dark"
    # Peau foncée bien éclairée (visage ~70) : jamais « trop sombre ». L'ancienne
    # règle (moyenne < 70) l'aurait signalé.
    dark_skin = np.full((480, 640), 66, np.uint8)
    assert assess(shape, face(0.5, 0.5, 0.3), dark_skin)["light"] == "ok"
    noisy = np.clip(np.random.default_rng(0).normal(80, 12, (480, 640)), 0, 255).astype(np.uint8)
    assert assess(shape, face(0.5, 0.5, 0.3), noisy)["light"] == "dark"   # gain élevé : vraie pénombre
    assert assess(shape, face(0.5, 0.5, 0.08), lit)["framing"] == "far"
    assert assess(shape, face(0.5, 0.5, 0.7), lit)["framing"] == "close"
    assert assess(shape, face(0.15, 0.5, 0.25), lit)["framing"] == "off"


def test_wizard_choices_are_applied(window, monkeypatch):
    from PySide6 import QtWidgets

    from fatigue_guard.ui import onboarding

    started = []
    monkeypatch.setattr(window.engine, "start", lambda: started.append(True))

    def fake_exec(self):
        self._pick_profile("conduite")
        self.go(3)
        self.fullscreen.setChecked(False)
        self.go(4)
        assert "Conduite" in " ".join(
            w.text() for w in self.findChildren(QtWidgets.QLabel))
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(onboarding.Onboarding, "exec", fake_exec)
    assert window.run_wizard() is True
    saved = store.load()
    assert saved.onboarded and saved.profile == "conduite" and saved.fullscreen_alarm is False
    assert window.engine.profile.key == "conduite"
    assert started  # « Démarrer la surveillance maintenant » est coché par défaut


def test_skipped_wizard_does_not_come_back_and_restores_theme(window, monkeypatch):
    from PySide6 import QtWidgets

    from fatigue_guard.ui import onboarding, theme

    window._setting_changed("theme", "sombre")

    def fake_exec(self):
        self._pick_theme("clair")  # aperçu en direct…
        assert theme.current_theme() == "clair"
        return QtWidgets.QDialog.Rejected  # … puis « Passer l'assistant »

    monkeypatch.setattr(onboarding.Onboarding, "exec", fake_exec)
    assert window.run_wizard() is False
    assert theme.current_theme() == "sombre"
    assert store.load().onboarded is True
    assert store.load().profile == store.Settings().profile


def test_mini_window_toggle_is_remembered(window):
    window.home.mini_btn.click()
    assert window.mini.isVisible() and window.settings.mini_window
    window.mini._close()
    assert not window.mini.isVisible()
    assert store.load().mini_window is False
    assert window.tray_mini.isChecked() is False
