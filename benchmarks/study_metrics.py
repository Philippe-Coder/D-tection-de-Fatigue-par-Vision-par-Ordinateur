"""Quelles mesures de qualité sont indépendantes de la teinte de peau et insensibles au bruit ?

Usage : python -I study_metrics.py <yeux ouverts> <yeux fermés>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bench_image as B  # noqa: E402
from fatigue_guard import quality  # noqa: E402


def face_roi(gray, pts):
    x0, y0, x1, y1 = quality.face_box(gray.shape, pts)
    return gray[y0:y1, x0:x1]


def sharp_current(gray, pts):
    roi = face_roi(gray, pts)
    small = cv2.resize(roi, (96, 96), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def sharp_robust(gray, pts):
    """Netteté insensible au bruit : énergie des bords à 48 px, rapportée au contraste.

    À 48 px, le bruit d'un pixel est moyenné ; un flou optique, lui, efface les bords.
    """
    roi = face_roi(gray, pts).astype(np.float32)
    small = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    contrast = float(np.percentile(small, 95) - np.percentile(small, 5)) + 1.0
    return float(np.percentile(mag, 90) / contrast)


def highlights(gray, pts):
    return float(np.percentile(face_roi(gray, pts), 95))


CONDS = ["référence", "lumière ×0.25", "lumière ×0.12", "lumière ×0.06", "lumière ×0.03",
         "flou σ=1.5", "flou σ=3.0", "flou σ=5.0", "bougé 15 px"]


def main(open_dir, closed_dir):
    det = B.Detector()
    refs = []
    B.load_refs(det, Path(open_dir), 0, refs)
    B.load_refs(det, Path(closed_dir), 1, refs)
    print(f"{'condition':<15}{'peau':<8}{'moy':>6}{'p95':>6}{'bruit':>7}{'net.act':>9}{'net.rob':>9}{'visage':>8}")
    for name in CONDS:
        fn = B.CONDITIONS[name]
        for t in B.TONES:
            vals = {k: [] for k in ("mean", "p95", "noise", "cur", "rob")}
            found = n = 0
            for frame, _, pts, g in refs:
                if g != t:
                    continue
                n += 1
                img = fn(frame)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                r = det.read(img)
                found += r is not None
                p = pts if r is None else r["pts"]   # mesures possibles même sans détection
                vals["mean"].append(float(face_roi(gray, p).mean()))
                vals["p95"].append(highlights(gray, p))
                nz = B.noise_level(gray, p)
                if nz is not None:
                    vals["noise"].append(nz)
                vals["cur"].append(sharp_current(gray, p))
                vals["rob"].append(sharp_robust(gray, p))
            md = {k: float(np.median(v)) if v else float("nan") for k, v in vals.items()}
            print(f"{name:<15}{t:<8}{md['mean']:6.0f}{md['p95']:6.0f}{md['noise']:7.1f}"
                  f"{md['cur']:9.0f}{md['rob']:9.3f}{found / max(n, 1) * 100:7.0f} %")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
