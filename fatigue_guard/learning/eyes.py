"""Modèle des yeux personnel (niveau 3) : la dernière couche du CNN, apprise sur vos yeux.

Facultatif et désactivé par défaut. C'est la seule partie de Fatigue Guard qui
garde des images :
- collecte : pendant le test guidé lancé avec `fatigue-guard evaluate
  --collect-eyes`, de petites images de vos yeux (32×32 pixels, niveaux de
  gris) sont gardées. La consigne de chaque pose dit si les yeux sont ouverts
  ou fermés : c'est l'étiquette. Les images restent dans
  `~/.fatigue_guard/personnel/` et ne quittent jamais le PC ;
- entraînement : le CNN général sert d'extracteur de caractéristiques (128
  valeurs par œil). On n'apprend qu'une régression logistique sur ces valeurs
  et sur l'avis du CNN général, en NumPy, en quelques secondes. Pas de PyTorch ;
- validation : une partie des images est mise de côté (la session la plus
  récente, ou la fin de chaque pose s'il n'y en a qu'une). Le modèle personnel
  n'est adopté que s'il fait mieux que le modèle général sur ces images, sans
  jamais détecter moins de « yeux fermés » ;
- effacement : `fatigue-guard eyes delete`, ou Réglages → Apprentissage.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import DATA_DIR

PERSONAL_DIR = DATA_DIR / "personnel"
HEAD_FILE = "eye_head.json"
SAMPLE_EVERY_S = 0.1        # deux yeux toutes les 0,1 s pendant une pose
SKIP_START_S = 1.0          # le temps de prendre la pose
OPEN_MAX_MP = 0.6           # pose « yeux ouverts » : on écarte les clignements
CLOSED_MIN_MP = 0.25        # pose « yeux fermés » : on écarte les yeux entrouverts
MIN_TRAIN = 150             # images minimales par classe pour entraîner
MIN_VALID = 40              # et pour valider
MIN_GAIN = 0.01             # gain minimal de précision équilibrée pour adopter
VALID_FRACTION = 0.30
GAP_FRACTION = 0.05         # images écartées entre apprentissage et validation
L2_CHOICES = (1.0, 10.0, 100.0, 1000.0)   # choisie par validation interne
L2_GENERAL = 0.01


def folder(root: Path | None = None) -> Path:
    return root or PERSONAL_DIR


# ------------------------------------------------------------------ collecte
class Collector:
    """Garde les yeux d'une session de test guidé, étiquetés par la consigne."""

    def __init__(self) -> None:
        self.images: list[np.ndarray] = []
        self.labels: list[int] = []
        self.steps: list[str] = []
        self._last = -1e9

    def add(self, t: float, images: list[np.ndarray], closed: bool, step: str,
            eye_mp: float | None) -> None:
        if t - self._last < SAMPLE_EVERY_S or not images:
            return
        # Garde-fou d'étiquette : un clignement pendant une pose « ouverte »,
        # ou un œil entrouvert pendant une pose « fermée », est écarté.
        if eye_mp is not None and (eye_mp > OPEN_MAX_MP if not closed else eye_mp < CLOSED_MIN_MP):
            return
        self._last = t
        for img in images:
            self.images.append(np.asarray(img, np.uint8))
            self.labels.append(int(closed))
            self.steps.append(step)

    def counts(self) -> tuple[int, int]:
        closed = sum(self.labels)
        return len(self.labels) - closed, closed

    def save(self, root: Path | None = None) -> Path | None:
        if not self.images:
            return None
        out = folder(root)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"yeux_{datetime.now():%Y%m%d_%H%M%S}.npz"
        np.savez_compressed(path, x=np.stack(self.images), y=np.array(self.labels, np.int8),
                            step=np.array(self.steps))
        return path


@dataclass
class Dataset:
    x: np.ndarray          # (N, 32, 32) uint8
    y: np.ndarray          # (N,) 0 = ouvert, 1 = fermé
    session: np.ndarray    # (N,) numéro de session (ordre chronologique)
    step: np.ndarray       # (N,) pose
    order: np.ndarray      # (N,) rang dans la session

    def __len__(self) -> int:
        return len(self.y)


def sessions(root: Path | None = None) -> list[Path]:
    return sorted(folder(root).glob("yeux_*.npz"))


def load_dataset(root: Path | None = None) -> Dataset | None:
    xs, ys, ss, st, od = [], [], [], [], []
    for i, path in enumerate(sessions(root)):
        try:
            with np.load(path, allow_pickle=False) as data:
                x, y, step = data["x"], data["y"], data["step"]
        except (OSError, KeyError, ValueError):
            continue
        if len(x) != len(y) or x.ndim != 3:
            continue
        xs.append(x)
        ys.append(y.astype(np.int64))
        ss.append(np.full(len(y), i))
        st.append(step.astype(str))
        od.append(np.arange(len(y)))
    if not xs:
        return None
    return Dataset(np.concatenate(xs), np.concatenate(ys), np.concatenate(ss),
                   np.concatenate(st), np.concatenate(od))


def split(data: Dataset, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Indices d'apprentissage et de validation (parmi `idx`, par défaut toutes les images).

    Deux images voisines dans le temps sont presque identiques : un tirage au
    hasard surestimerait le modèle. Avec plusieurs sessions, on valide sur la
    plus récente ; sinon sur la fin de chaque pose, après un intervalle écarté.
    """
    idx = np.arange(len(data)) if idx is None else idx
    if len(np.unique(data.session[idx])) >= 2:
        last = data.session[idx].max()
        return idx[data.session[idx] != last], idx[data.session[idx] == last]
    train, valid = [], []
    for step in np.unique(data.step[idx]):
        members = idx[data.step[idx] == step]
        members = members[np.argsort(data.order[members])]
        n = len(members)
        cut = int(round(n * (1 - VALID_FRACTION - GAP_FRACTION)))
        start = int(round(n * (1 - VALID_FRACTION)))
        train.extend(members[:cut])
        valid.extend(members[start:])
    return np.array(train, int), np.array(valid, int)


# ------------------------------------------------------------------ modèle
@dataclass
class PersonalHead:
    mean: np.ndarray       # (128,)
    std: np.ndarray        # (128,)
    w: np.ndarray          # (128,)
    a: float               # poids de l'avis du CNN général
    b: float
    model: str = ""        # empreinte du CNN général pour lequel elle a été apprise
    report: dict | None = None

    def logit(self, feats: np.ndarray, logits: np.ndarray) -> np.ndarray:
        z = (feats - self.mean) / self.std
        general = (logits[:, 1] - logits[:, 0])
        return z @ self.w + self.a * general + self.b

    def predict(self, feats: np.ndarray, logits: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.logit(feats, logits), -30, 30)))

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(),
                "a": self.a, "b": self.b, "model": self.model, "report": self.report or {}}

    @classmethod
    def from_dict(cls, d: dict) -> PersonalHead:
        return cls(np.array(d["mean"], float), np.array(d["std"], float),
                   np.array(d["w"], float), float(d["a"]), float(d["b"]),
                   str(d.get("model", "")), d.get("report") or {})


def fit_head(feats: np.ndarray, logits: np.ndarray, y: np.ndarray,
             l2: float = 30.0) -> PersonalHead:
    """Régression logistique (Newton) sur les caractéristiques et l'avis du CNN général.

    La régularisation `l2` pèse sur les 128 caractéristiques, presque pas sur
    l'avis général : plus elle est forte, plus le modèle personnel reste
    proche du général.
    """
    mean = feats.mean(axis=0)
    std = feats.std(axis=0) + 1e-3
    z = (feats - mean) / std
    general = (logits[:, 1] - logits[:, 0])[:, None]
    x = np.hstack([z, general, np.ones((len(y), 1))])
    d = x.shape[1]
    reg = np.full(d, l2)
    reg[-2], reg[-1] = L2_GENERAL, 0.0
    # Classes équilibrées : autant de poids aux yeux fermés qu'aux ouverts.
    n1 = max(1, int(y.sum()))
    n0 = max(1, len(y) - n1)
    sw = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))
    theta = np.zeros(d)
    theta[-2] = 1.0                    # départ : l'avis du CNN général
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ theta, -30, 30)))
        grad = x.T @ (sw * (p - y)) + reg * theta
        hess = (x * (sw * p * (1 - p))[:, None]).T @ x + np.diag(reg + 1e-6)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.abs(step).max() < 1e-7:
            break
    return PersonalHead(mean, std, theta[:-2], float(theta[-2]), float(theta[-1]))


def metrics(p_closed: np.ndarray, y: np.ndarray) -> dict:
    pred = p_closed >= 0.5
    closed, opened = y == 1, y == 0
    recall_closed = float(pred[closed].mean()) if closed.any() else 0.0
    recall_open = float((~pred[opened]).mean()) if opened.any() else 0.0
    return {"accuracy": float((pred == closed).mean()), "recall_closed": recall_closed,
            "recall_open": recall_open, "balanced": (recall_closed + recall_open) / 2,
            "n": int(len(y))}


# ------------------------------------------------------------------ entraînement
def extract(cnn, images: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    from ..eye_cnn import preprocess

    logits, feats = [], []
    for i in range(0, len(images), batch):
        chunk = np.stack([preprocess(img) for img in images[i:i + batch]])
        lg, ft = cnn.infer(chunk)
        if ft is None:
            raise RuntimeError("Ce modèle CNN n'expose pas ses caractéristiques.")
        logits.append(lg)
        feats.append(ft)
    return np.concatenate(logits), np.concatenate(feats)


def should_adopt(general: dict, personal: dict) -> bool:
    """Le modèle personnel doit faire mieux, sans jamais reconnaître moins de « fermés »."""
    return (personal["balanced"] >= general["balanced"] + MIN_GAIN
            and personal["recall_closed"] >= general["recall_closed"])


def choose_l2(data: Dataset, tr: np.ndarray, feats: np.ndarray, logits: np.ndarray) -> float:
    """Force de régularisation choisie sur les seules images d'apprentissage.

    Elles sont redécoupées comme pour la validation finale ; à égalité, on
    garde la plus forte (le modèle le plus proche du général). Les images de
    contrôle final ne servent jamais à ce choix.
    """
    inner_tr, inner_va = split(data, tr)
    y = data.y
    if (len(np.unique(y[inner_tr])) < 2 or len(np.unique(y[inner_va])) < 2):
        return max(L2_CHOICES)
    best, best_score = max(L2_CHOICES), -1.0
    for l2 in sorted(L2_CHOICES, reverse=True):
        head = fit_head(feats[inner_tr], logits[inner_tr], y[inner_tr], l2)
        score = metrics(head.predict(feats[inner_va], logits[inner_va]), y[inner_va])["balanced"]
        if score > best_score + 1e-9:
            best, best_score = l2, score
    return best


def train(cnn, root: Path | None = None) -> dict:
    """Entraîne, valide, et adopte la tête personnelle seulement si elle fait mieux.

    Renvoie un rapport : {"status": …, "message": …, "general": …, "personal": …}.
    """
    from ..eye_cnn import model_id, softmax_closed

    data = load_dataset(root)
    if data is None:
        return {"status": "no_data", "message": "Aucune image d'yeux collectée. Lancez "
                "`fatigue-guard evaluate --collect-eyes`."}
    tr, va = split(data)
    counts = {"train": (int((data.y[tr] == 0).sum()), int((data.y[tr] == 1).sum())),
              "valid": (int((data.y[va] == 0).sum()), int((data.y[va] == 1).sum()))}
    if min(counts["train"]) < MIN_TRAIN or min(counts["valid"]) < MIN_VALID:
        return {"status": "not_enough", "counts": counts,
                "message": f"Pas assez d'images : il faut au moins {MIN_TRAIN} yeux ouverts et "
                           f"{MIN_TRAIN} yeux fermés pour apprendre, et {MIN_VALID} de chaque "
                           "pour vérifier. Refaites le test guidé avec --collect-eyes."}
    logits, feats = extract(cnn, data.x)
    l2 = choose_l2(data, tr, feats, logits)
    head = fit_head(feats[tr], logits[tr], data.y[tr], l2)
    general = metrics(softmax_closed(logits[va]), data.y[va])
    personal = metrics(head.predict(feats[va], logits[va]), data.y[va])
    adopted = should_adopt(general, personal)
    report = {"general": general, "personal": personal, "counts": counts, "l2": l2,
              "sessions": int(len(np.unique(data.session))), "trained": time.time()}
    path = folder(root) / HEAD_FILE
    if adopted:
        head.model, head.report = model_id(cnn.path), report
        path.write_text(json.dumps(head.to_dict()), encoding="utf-8")
        message = "Modèle personnel adopté : il reconnaît mieux vos yeux que le modèle général."
    else:
        path.unlink(missing_ok=True)   # un ancien modèle non confirmé n'est pas gardé
        message = ("Modèle général conservé : le modèle personnel ne fait pas mieux sur vos "
                   "images de contrôle.")
    return {"status": "adopted" if adopted else "kept_general", "message": message, **report}


def load_head(model: str, root: Path | None = None) -> PersonalHead | None:
    """Tête adoptée pour ce CNN, ou None (absente, illisible, ou autre modèle)."""
    try:
        head = PersonalHead.from_dict(json.loads((folder(root) / HEAD_FILE).read_text("utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if head.model != model or head.w.shape != head.mean.shape:
        return None
    return head


def status(root: Path | None = None) -> dict:
    files = sessions(root)
    data = load_dataset(root)
    n_closed = int(data.y.sum()) if data is not None else 0
    n_open = (len(data) - n_closed) if data is not None else 0
    head_report = None
    try:
        head_report = json.loads((folder(root) / HEAD_FILE).read_text("utf-8")).get("report")
    except (OSError, ValueError):
        pass
    return {"sessions": len(files), "open": n_open, "closed": n_closed,
            "adopted": head_report is not None, "report": head_report}


def describe(root: Path | None = None) -> list[str]:
    s = status(root)
    if not s["sessions"]:
        return []
    line = (f"Modèle des yeux personnel : {s['open'] + s['closed']} images "
            f"({s['sessions']} collecte{'s' if s['sessions'] > 1 else ''}) · ")
    if s["adopted"]:
        g, p = s["report"]["general"], s["report"]["personal"]
        line += (f"adopté, {p['balanced'] * 100:.0f} % de bonnes réponses contre "
                 f"{g['balanced'] * 100:.0f} % pour le modèle général")
    else:
        line += "modèle général conservé"
    return [line]


def delete_all(root: Path | None = None) -> None:
    """Efface toutes les images d'yeux et le modèle personnel."""
    shutil.rmtree(folder(root), ignore_errors=True)
