"""Modèle des yeux personnel (niveau 3) : collecte, validation, adoption, effacement.

Aucune vraie image d'yeux : données synthétiques et faux CNN.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from fatigue_guard import eye_cnn
from fatigue_guard.learning import eyes

RNG = np.random.default_rng(7)


# ------------------------------------------------------------------ CNN livré
def test_shipped_model_exposes_features_with_unchanged_logits():
    cnn = eye_cnn.EyeStateCNN.load(personal=False)
    if cnn is None:
        pytest.skip("CNN des yeux absent")
    assert cnn.has_features and not cnn.personal
    images = [RNG.integers(0, 255, (32, 32), dtype=np.uint8) for _ in range(6)]
    batch = np.stack([eye_cnn.preprocess(i) for i in images])
    logits, feats = cnn.infer(batch)
    assert logits.shape == (6, 2) and feats.shape == (6, eye_cnn.FEATURE_SIZE)
    # Sans tête personnelle : exactement le softmax du modèle général.
    assert np.allclose(cnn.closed_probabilities(images), eye_cnn.softmax_closed(logits))


def test_personal_head_is_loaded_only_for_its_own_model():
    path = eye_cnn.find_model()
    if path is None:
        pytest.skip("CNN des yeux absent")
    head = eyes.PersonalHead(np.zeros(128), np.ones(128), np.zeros(128), 0.0, 10.0,
                             model=eye_cnn.model_id(path))
    eyes.PERSONAL_DIR.mkdir(parents=True)
    (eyes.PERSONAL_DIR / eyes.HEAD_FILE).write_text(json.dumps(head.to_dict()), "utf-8")
    cnn = eye_cnn.EyeStateCNN.load()
    assert cnn.personal
    images = [np.full((32, 32), 128, np.uint8)] * 2
    assert np.all(cnn.closed_probabilities(images) > 0.99)        # b = +10 : « fermé »
    assert not eye_cnn.EyeStateCNN.load(personal=False).personal
    head.model = "autre-modele"
    (eyes.PERSONAL_DIR / eyes.HEAD_FILE).write_text(json.dumps(head.to_dict()), "utf-8")
    assert not eye_cnn.EyeStateCNN.load().personal                # autre CNN : ignorée


def test_eye_images_are_32px_grayscale():
    lm = np.full((478, 3), 0.1)
    from fatigue_guard.features import LEFT_EYE_LOOP, RIGHT_EYE_LOOP

    w, h = 640, 480
    for (cx, cy), loop, (a, b) in (((220, 240), RIGHT_EYE_LOOP, (33, 133)),
                                   ((420, 240), LEFT_EYE_LOOP, (362, 263))):
        pa, pb = np.array([cx - 30, cy]), np.array([cx + 30, cy])
        for i, k in enumerate(loop):
            lm[k, :2] = (pa + (pb - pa) * i / (len(loop) - 1)) / (w, h)
        lm[a, :2], lm[b, :2] = pa / (w, h), pb / (w, h)
    images = eye_cnn.eye_images(np.zeros((h, w, 3), np.uint8), lm)
    assert len(images) == 2 and all(i.shape == (32, 32) and i.dtype == np.uint8 for i in images)


# ------------------------------------------------------------------ collecte
def test_collector_filters_doubtful_labels_and_roundtrips(tmp_path):
    c = eyes.Collector()
    img = [np.zeros((32, 32), np.uint8)] * 2
    c.add(0.0, img, False, "reference", 0.05)
    c.add(0.05, img, False, "reference", 0.05)      # trop tôt : échantillonnage 0,1 s
    c.add(0.2, img, False, "reference", 0.9)        # clignement pendant « ouverts » : écarté
    c.add(0.4, img, True, "yeux_fermes", 0.1)       # œil entrouvert pendant « fermés » : écarté
    c.add(0.6, img, True, "yeux_fermes", 0.8)
    assert c.counts() == (2, 2)
    path = c.save(tmp_path)
    assert path.name.startswith("yeux_") and path.suffix == ".npz"
    data = eyes.load_dataset(tmp_path)
    assert data.x.shape == (4, 32, 32) and data.y.tolist() == [0, 0, 1, 1]
    assert eyes.Collector().save(tmp_path) is None


def test_evaluation_labels_each_pose():
    from fatigue_guard.evaluation import STEPS, eye_label

    labels = {s.key: eye_label(s) for s in STEPS}
    assert labels["reference"] is False and labels["telephone"] is False
    assert labels["yeux_fermes"] is True and labels["arriere_fermes"] is True
    assert labels["baillement"] is None and labels["lunettes"] is None
    assert sum(v is True for v in labels.values()) >= 5
    assert sum(v is False for v in labels.values()) >= 5


# ------------------------------------------------------------------ validation
def _dataset(n_per_step=100, sessions=1):
    steps = ["a_ouverts", "b_ouverts", "c_fermes", "d_fermes"]
    y = np.concatenate([np.full(n_per_step, int("fermes" in s)) for s in steps] * sessions)
    st = np.concatenate([np.full(n_per_step, s) for s in steps] * sessions)
    order = np.concatenate([np.arange(n_per_step)] * len(steps) * sessions)
    session = np.repeat(np.arange(sessions), n_per_step * len(steps))
    return eyes.Dataset(np.zeros((len(y), 32, 32), np.uint8), y, session, st, order)


def test_split_keeps_validation_apart_in_time():
    data = _dataset()
    tr, va = eyes.split(data)
    assert not set(tr) & set(va)
    for step in np.unique(data.step):
        t_order = data.order[tr][data.step[tr] == step]
        v_order = data.order[va][data.step[va] == step]
        assert t_order.max() < v_order.min() - 3          # intervalle écarté entre les deux
    data2 = _dataset(sessions=2)
    tr2, va2 = eyes.split(data2)
    assert set(data2.session[va2]) == {1} and set(data2.session[tr2]) == {0}


class FakeCNN:
    """Faux CNN : `features` = 128 premiers pixels ; avis général = bruit (ou bon)."""

    def __init__(self, path: Path, general_good: bool = False, informative: bool = True):
        self.path = path
        self.general_good = general_good
        self.informative = informative

    def infer(self, batch):
        flat = batch.reshape(len(batch), -1)
        feats = flat[:, :128] if self.informative else RNG.random((len(batch), 128))
        signal = flat[:, :128].mean(axis=1) - flat[:, 128:].mean(axis=1)
        g = signal * 20 if self.general_good else RNG.normal(0, 1, len(batch))
        return np.stack([np.zeros(len(batch)), g], axis=1), feats


def _write_session(root: Path, n=500):
    """Yeux « fermés » : bande claire en haut de l'image ; « ouverts » : en bas."""
    x, y, steps = [], [], []
    for label, step in ((0, "ouverts"), (1, "fermes")):
        for _ in range(n):
            img = RNG.integers(0, 120, (32, 32)).astype(np.uint8)
            rows = slice(0, 4) if label else slice(28, 32)
            img[rows] = RNG.integers(160, 255, (4, 32))
            x.append(img)
            y.append(label)
            steps.append(step)
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "yeux_20260101_000000.npz", x=np.stack(x),
                        y=np.array(y, np.int8), step=np.array(steps))


def test_personal_model_is_adopted_only_when_it_beats_the_general_one(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"modele")
    root = tmp_path / "perso"
    _write_session(root)

    report = eyes.train(FakeCNN(model), root)          # général inutile, caractéristiques utiles
    assert report["status"] == "adopted"
    assert report["personal"]["balanced"] > 0.95 > report["general"]["balanced"] + 0.3
    head = eyes.load_head(eye_cnn.model_id(model), root)
    assert head is not None and head.report["l2"] in eyes.L2_CHOICES

    # Caractéristiques sans information : pas mieux que le général -> rien d'adopté,
    # et l'ancien modèle personnel est retiré.
    report = eyes.train(FakeCNN(model, general_good=True, informative=False), root)
    assert report["status"] == "kept_general"
    assert eyes.load_head(eye_cnn.model_id(model), root) is None


def test_not_enough_images_changes_nothing(tmp_path):
    root = tmp_path / "perso"
    _write_session(root, n=60)
    report = eyes.train(FakeCNN(tmp_path / "m.onnx"), root)
    assert report["status"] == "not_enough"
    assert eyes.train(FakeCNN(tmp_path / "m.onnx"), tmp_path / "vide")["status"] == "no_data"


@pytest.mark.parametrize("personal, adopted", [
    ({"balanced": 0.95, "recall_closed": 0.95}, True),
    ({"balanced": 0.905, "recall_closed": 0.95}, False),   # gain trop faible
    ({"balanced": 0.99, "recall_closed": 0.89}, False),    # moins de « fermés » reconnus
])
def test_adoption_rule(personal, adopted):
    """Garde-fou : mieux au total, et jamais moins d'yeux fermés reconnus."""
    general = {"balanced": 0.90, "recall_closed": 0.90}
    assert eyes.should_adopt(general, personal) is adopted


def test_status_describe_and_delete(tmp_path):
    root = tmp_path / "perso"
    assert eyes.status(root)["sessions"] == 0 and eyes.describe(root) == []
    _write_session(root)
    model = tmp_path / "m.onnx"
    model.write_bytes(b"m")
    eyes.train(FakeCNN(model), root)
    s = eyes.status(root)
    assert s["sessions"] == 1 and s["open"] == 500 and s["closed"] == 500 and s["adopted"]
    assert "adopté" in eyes.describe(root)[0]
    eyes.delete_all(root)
    assert not root.exists()


def test_end_of_guided_test_saves_then_trains_with_the_real_cnn(tmp_path):
    """Fin du test guidé : images enregistrées, puis apprentissage validé (vrai CNN)."""
    if eye_cnn.find_model() is None:
        pytest.skip("CNN des yeux absent")
    from rich.console import Console

    from fatigue_guard.evaluation import finish_collection

    c = eyes.Collector()
    for i in range(400):
        for closed, step in ((False, "reference"), (True, "yeux_fermes")):
            img = RNG.integers(0, 120, (32, 32)).astype(np.uint8)
            img[(slice(0, 4) if closed else slice(28, 32))] = 220
            c.add((2 * i + closed) * 0.2, [img, img], closed, step, 0.8 if closed else 0.05)
    console = Console(record=True, width=200)
    report = finish_collection(console, c, tmp_path / "perso")
    assert report["status"] in ("adopted", "kept_general")
    assert len(eyes.sessions(tmp_path / "perso")) == 1
    text = console.export_text()
    assert "Yeux collectés : 800 ouverts, 800 fermés" in text and "Images de contrôle" in text


def test_window_says_when_eye_images_are_kept(tmp_path, monkeypatch):
    """La mention « aucune image enregistrée » reste vraie ; le bouton efface tout."""
    import os

    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard import alerts
    from fatigue_guard import settings as store
    from fatigue_guard.ui import window as win_mod

    win_mod.create_app()
    monkeypatch.setattr(store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(alerts, "loop", lambda *a, **k: None)
    w = win_mod.MainWindow(store.Settings(), port=8795, persist=False)
    try:
        assert "Aucune image enregistrée" in w.privacy.text()
        assert not w.settings_page.eyes_delete.isEnabled()
        _write_session(eyes.PERSONAL_DIR, n=10)
        w._refresh_learning()
        assert "Images d'yeux : sur ce PC" in w.privacy.text()
        assert w.settings_page.eyes_delete.isEnabled()
        w.settings_page.eyes_delete_requested.emit()
        assert not eyes.PERSONAL_DIR.exists()
        assert "Aucune image enregistrée" in w.privacy.text()
    finally:
        w.engine.stop(wait=True)
        w.server.stop()
        w.tray.hide()
        w.deleteLater()


def test_cli_eyes_status_and_delete(capsys):
    from fatigue_guard.cli import main

    assert main(["eyes"]) == 0
    assert "evaluate --collect-eyes" in capsys.readouterr().out
    _write_session(eyes.PERSONAL_DIR, n=10)
    assert main(["eyes", "status"]) == 0
    assert "10 yeux ouverts" in capsys.readouterr().out
    assert main(["eyes", "delete", "-y"]) == 0
    assert not eyes.PERSONAL_DIR.exists()
    assert main(["evaluate", "--collect-eyes", "--no-cnn"]) == 2
