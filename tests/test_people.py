"""Plusieurs personnes : suivi, analyse indépendante, interface (visages publics FairFace)."""
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from fatigue_guard import engine as engine_mod
from fatigue_guard import people
from fatigue_guard.people import Box, PeopleTracker

FACES = sorted((Path(__file__).parent / "data" / "faces").glob("visage_*.jpg"))
RNG = np.random.default_rng(4)


# ------------------------------------------------------------------ suivi (pur)
def test_new_faces_become_people_and_keep_their_number():
    tr = PeopleTracker()
    created = tr.update(0.0, [Box(100, 100, 80, 80), Box(600, 120, 70, 70)])
    assert [k.id for k in created] == [1, 2]
    # Elles bougent un peu : mêmes personnes, pas de nouvelle création.
    assert tr.update(1.0, [Box(110, 104, 80, 80), Box(590, 118, 70, 70)]) == []
    assert tr.tracks[1].box.x == 110 and tr.tracks[2].box.x == 590


def test_a_person_returning_to_her_seat_gets_her_number_back():
    tr = PeopleTracker()
    tr.update(0.0, [Box(100, 100, 80, 80), Box(600, 120, 70, 70)])
    tr.update(1.0, [Box(600, 120, 70, 70)])                 # la personne 1 sort du champ
    assert tr.tracks[1].lost_for(30.0) > people.LOST_S
    tr.update(30.0, [Box(130, 110, 80, 80), Box(600, 120, 70, 70)])   # revenue, un peu décalée
    assert sorted(tr.tracks) == [1, 2]
    tr.update(31.0 + people.SEAT_S, [Box(600, 120, 70, 70)])  # partie trop longtemps : oubliée
    assert 1 not in tr.tracks


def test_people_are_analysed_in_turn_with_the_main_one_first():
    tr = PeopleTracker()
    tr.update(0.0, [Box(100 + 200 * i, 100, 80, 80) for i in range(5)])
    seen = []
    for step in range(5):
        batch = tr.due(float(step), budget=2, primary=3)
        assert batch[0].id == 3                              # la personne affichée, toujours
        for k in batch:
            k.last_update = float(step)
        seen += [k.id for k in batch[1:]]
    assert set(seen) == {1, 2, 4, 5}                         # les autres, à tour de rôle
    tr.tracks[2].enabled = False
    assert all(k.id != 2 for k in tr.due(9.0, budget=5))     # non surveillée : jamais analysée


def test_tile_duplicates_are_merged_and_limits_respected():
    full = Box(100, 100, 80, 80, 0.9)
    partial = Box(150, 105, 35, 70, 0.95)                    # même visage coupé par une tuile
    other = Box(400, 100, 80, 80, 0.8)
    assert people.merge_boxes([partial, full, other]) == [full, other]
    tr = PeopleTracker(max_people=2)
    tr.update(0.0, [Box(100 * i, 0, 60, 60) for i in range(5)])
    assert len(tr.tracks) == 2


def test_bundled_small_model_is_used_without_download(tmp_path, monkeypatch):
    """Régression (v1.7.0) : le modèle de détection (230 Ko), livré avec l'application,
    était ignoré par un seuil de 1 Mo et retéléchargé au premier usage."""
    from fatigue_guard import detector

    bundled = tmp_path / "livres"
    bundled.mkdir()
    (bundled / people.DETECTOR_MODEL_NAME).write_bytes(b"\0" * 229_746)
    monkeypatch.setattr(detector, "PROJECT_MODELS", bundled)
    monkeypatch.setattr(detector, "MODEL_DIR", tmp_path / "telecharges")
    monkeypatch.setattr(detector.urllib.request, "urlretrieve",
                        lambda *a: pytest.fail("téléchargement inutile"))
    assert people.ensure_detector_model() == bundled / people.DETECTOR_MODEL_NAME


def test_crop_coordinates_map_back_to_the_frame():
    box = Box(400, 300, 100, 100)
    crop = people.crop_box(box, 1280, 720)
    center = np.array([[0.5, 0.5, 0.0]], np.float32)
    mapped = people.to_frame(center, crop, 1280, 720)
    assert abs(mapped[0, 0] * 1280 - 450) < 1 and abs(mapped[0, 1] * 720 - 350) < 1
    assert people.tier(120) == "complete" and people.tier(70) == "reduite"
    assert people.tier(40) == "loin"


# ------------------------------------------------------------------ vrais visages
def scene(widths=(110, 95, 85, 75)):
    """Scène 1280×720 : 4 visages publics de largeurs différentes, sur un fond neutre."""
    canvas = cv2.GaussianBlur(
        np.clip(RNG.normal(120, 18, (720, 1280, 3)), 0, 255).astype(np.uint8), (0, 0), 3)
    spots = [(250, 220), (1000, 200), (330, 540), (950, 520)]
    for path, w, (cx, cy) in zip(FACES, widths, spots):
        img = cv2.imread(str(path))
        scale = w / (0.45 * img.shape[1])              # le visage occupe ~45 % de la photo
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        h2, w2 = img.shape[:2]
        canvas[cy - h2 // 2:cy - h2 // 2 + h2, cx - w2 // 2:cx - w2 // 2 + w2] = img
    return canvas


needs_faces = pytest.mark.skipif(len(FACES) < 4, reason="visages de test absents")


@needs_faces
def test_tiles_find_far_faces_that_the_full_frame_misses():
    rgb = cv2.cvtColor(scene(), cv2.COLOR_BGR2RGB)
    search = people.FaceSearch()
    try:
        boxes = search.find(rgb)
    finally:
        search.close()
    assert len(boxes) == 4
    from fatigue_guard.detector import FaceDetector

    full = FaceDetector(max_faces=10)            # la méthode « une personne » : image entière
    try:
        assert len(full.detect(rgb, 0)) < 4
    finally:
        full.close()


@needs_faces
def test_engine_follows_each_person_separately(monkeypatch):
    frame = scene()

    class Cam:
        def read(self):
            time.sleep(0.02)
            noise = RNG.integers(-2, 3, frame.shape)
            return True, np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        def release(self):
            pass

    sizes = []
    monkeypatch.setattr(engine_mod, "open_camera", lambda _i, *size: (sizes.append(size), Cam())[1])
    eng = engine_mod.Engine("bureau", sound_enabled=False, record=False, use_cnn=False,
                            use_phone=False, use_hands=False)
    eng.mode = "supervision"
    eng.start()
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and len(eng.people_status()) < 4:
            time.sleep(0.2)
        time.sleep(2.0)
        status = eng.people_status()
        analyzers = {id(k.analyzer) for k in eng.people.tracks.values()}
        eng.set_person(status[1]["id"], enabled=False, name="Poste 2")
        time.sleep(1.0)
        after = {p["id"]: p for p in eng.people_status()}
        server = eng.status()
    finally:
        eng.stop()
    assert sizes and sizes[0] == (engine_mod.SUPERVISION_SIZE,)   # image agrandie
    assert len(status) == 4 and all(p["present"] for p in status)
    assert len(analyzers) == 4                                     # une analyse par personne
    assert sum(p["primary"] for p in status) == 1
    disabled = after[status[1]["id"]]
    assert disabled["name"] == "Poste 2" and not disabled["enabled"]
    assert server["mode"] == "supervision" and len(server["people"]) == 4
    assert eng.people.tracks == {}                                 # tout est oublié à l'arrêt


# ------------------------------------------------------------------ interface
pytest.importorskip("PySide6")


def test_people_panel_rows_and_signals():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard.ui.pages import PeoplePanel
    from fatigue_guard.ui.window import create_app

    create_app()
    panel = PeoplePanel()
    toggled, selected = [], []
    panel.toggled.connect(lambda i, on: toggled.append((i, on)))
    panel.selected.connect(selected.append)
    base = {"enabled": True, "primary": False, "present": True, "tier": "reduite",
            "state": "ATTENTIF", "state_label": "Attentif", "vigilance": 92.0, "reason": "",
            "box": [0, 0, 80, 80]}
    panel.set_people([{**base, "id": 1, "name": "Personne 1", "primary": True},
                      {**base, "id": 2, "name": "Personne 2", "present": False}])
    assert set(panel._rows) == {1, 2}
    assert "affichée" in panel._rows[1]["name"].text()
    assert "précision réduite" in panel._rows[1]["state"].text()
    assert "Absente" in panel._rows[2]["state"].text()
    panel._rows[2]["check"].setChecked(False)
    assert toggled == [(2, False)]
    panel.set_people([{**base, "id": 2, "name": "Personne 2"}])    # la personne 1 est partie
    assert set(panel._rows) == {2}
    panel.deleteLater()


def test_supervision_sleep_alarm_does_not_cover_the_screen(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard import alerts
    from fatigue_guard import settings as store
    from fatigue_guard.analyzer import Alert
    from fatigue_guard.ui import window as win_mod

    win_mod.create_app()
    monkeypatch.setattr(store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(alerts, "loop", lambda *a, **k: None)
    w = win_mod.MainWindow(store.Settings(mode="supervision"), port=8799, persist=False)
    shown = []
    monkeypatch.setattr(w.tray, "showMessage", lambda *a: shown.append(a))
    try:
        w.engine.mode = "supervision"
        w._add_alert(Alert("microsleep", "alarm", "Personne 2 — Yeux fermés depuis 2.0 s"))
        assert not w.alarm.isVisible()                 # quelqu'un d'autre s'endort
        assert shown and "Personne 2" in shown[-1][1]
    finally:
        w.server.stop()
        w.tray.hide()
        w.deleteLater()
