"""Seuils de qualité : dispersion image par image, par teinte, et test du contre-jour.

Usage : python -I study_thresholds.py <yeux ouverts> <yeux fermés>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bench_image as B  # noqa: E402
import study_metrics as S  # noqa: E402
from fatigue_guard import quality  # noqa: E402


def backlit(frame, pts, strength):
    """Contre-jour simulé : fond éclairci, visage assombri (l'exposition suit le fond)."""
    h, w = frame.shape[:2]
    hull = cv2.convexHull((pts[:, :2] * (w, h)).astype(np.int32))
    mask = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(mask, hull, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), 8)[..., None]
    img = frame.astype(np.float32)
    bg = np.clip(img * 1.0 + 255 * 0.55 * strength, 0, 255)          # fenêtre lumineuse
    face = img * (1 - 0.6 * strength)                                  # visage sous-exposé
    return B.jpeg(np.clip(face * mask + bg * (1 - mask), 0, 255).astype(np.uint8))


def bright_wall(frame, pts):
    """Fond très clair, visage BIEN éclairé : ce n'est PAS un contre-jour."""
    h, w = frame.shape[:2]
    hull = cv2.convexHull((pts[:, :2] * (w, h)).astype(np.int32))
    mask = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(mask, hull, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), 8)[..., None]
    wall = np.full_like(frame, 225, dtype=np.float32)
    return B.jpeg((frame.astype(np.float32) * mask + wall * (1 - mask)).astype(np.uint8))


def pct(values, qs=(5, 50, 95)):
    return " ".join(f"{np.percentile(values, q):6.2f}" for q in qs) if values else "—"


def main(open_dir, closed_dir):
    det = B.Detector()
    refs = []
    B.load_refs(det, Path(open_dir), 0, refs)
    B.load_refs(det, Path(closed_dir), 1, refs)

    print("Netteté robuste par image (5e, 50e, 95e centiles)")
    for name in ("référence", "flou σ=1.5", "flou σ=3.0", "flou σ=5.0", "bougé 15 px",
                 "lumière ×0.12", "lumière ×0.03"):
        for t in B.TONES:
            vals = []
            for frame, _, pts, g in refs:
                if g == t:
                    img = B.CONDITIONS[name](frame)
                    vals.append(S.sharp_robust(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pts))
            print(f"  {name:<15}{t:<8}{pct(vals)}")

    print("\nBruit (joue) et bruit de l'image entière, par image")
    for name in ("référence", "lumière ×0.5", "lumière ×0.25", "lumière ×0.12", "lumière ×0.06",
                 "lumière ×0.03"):
        for t in B.TONES:
            cheek, whole = [], []
            for frame, _, pts, g in refs:
                if g != t:
                    continue
                gray = cv2.cvtColor(B.CONDITIONS[name](frame), cv2.COLOR_BGR2GRAY)
                nz = B.noise_level(gray, pts)
                if nz is not None:
                    cheek.append(nz)
                whole.append(B.frame_noise(gray))
            print(f"  {name:<15}{t:<8} joue {pct(cheek)}   image {pct(whole)}")

    print("\nContre-jour : règle actuelle vs règle sur les reflets du visage (p95)")
    for label, fn in (("lumière normale", lambda f, p: B.jpeg(f)),
                      ("mur clair, visage éclairé", bright_wall),
                      ("contre-jour léger", lambda f, p: backlit(f, p, 0.6)),
                      ("contre-jour fort", lambda f, p: backlit(f, p, 1.0))):
        for t in B.TONES:
            old = new = n = 0
            for frame, _, pts, g in refs:
                if g != t:
                    continue
                img = fn(frame, pts)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                m = quality.measure(gray, pts)
                p95 = S.highlights(gray, pts)
                bg, face = m["background"], m["face_light"]
                old += bg > quality.BACKLIGHT_BG and bg - face > quality.BACKLIGHT_GAP[0]
                new += bg > quality.BACKLIGHT_BG and bg - p95 > 75
                n += 1
            print(f"  {label:<27}{t:<8} actuelle {old / n * 100:5.1f} %   reflets {new / n * 100:5.1f} %")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
