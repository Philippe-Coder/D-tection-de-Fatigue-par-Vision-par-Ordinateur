"""Nouvelles règles de qualité sur de vrais visages : fausses alertes et alertes justes, par teinte.

Usage : python -I validate_quality.py <yeux ouverts> <yeux fermés>
Scénario par visage : 10 s d'image normale (repères de la personne), puis 8 s
dans la condition testée ; on relève le problème signalé à la fin.
"""
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
import bench_image as B  # noqa: E402
import study_thresholds as T  # noqa: E402
from fatigue_guard.quality import QualityMonitor  # noqa: E402

CASES = {
    "lumière normale": lambda f, p: B.jpeg(f),
    "mur clair, visage éclairé": T.bright_wall,
    "lumière ×0.25": lambda f, p: B.CONDITIONS["lumière ×0.25"](f),
    "lumière ×0.12": lambda f, p: B.CONDITIONS["lumière ×0.12"](f),
    "lumière ×0.06": lambda f, p: B.CONDITIONS["lumière ×0.06"](f),
    "contre-jour léger": lambda f, p: T.backlit(f, p, 0.6),
    "contre-jour fort": lambda f, p: T.backlit(f, p, 1.0),
    "flou σ=3": lambda f, p: B.CONDITIONS["flou σ=3.0"](f),
    "flou σ=5": lambda f, p: B.CONDITIONS["flou σ=5.0"](f),
}


def main(open_dir, closed_dir):
    det = B.Detector()
    refs = []
    B.load_refs(det, Path(open_dir), 0, refs)
    for case, fn in CASES.items():
        for tone in B.TONES:
            counts, n = Counter(), 0
            for frame, _, pts, g in refs:
                if g != tone:
                    continue
                n += 1
                q = QualityMonitor()
                normal = cv2.cvtColor(B.jpeg(frame), cv2.COLOR_BGR2GRAY)
                bad = cv2.cvtColor(fn(frame, pts), cv2.COLOR_BGR2GRAY)
                t = 0.0
                while t < 10:
                    q.update(t, normal, pts, 25.0)
                    t += 0.5
                while t < 18:
                    q.update(t, bad, pts, 25.0)
                    t += 0.5
                counts[q.issue.code if q.issue else "aucun"] += 1
            summary = "  ".join(f"{k} {v / n * 100:4.0f} %" for k, v in counts.most_common())
            print(f"{case:<27}{tone:<8}{summary}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
