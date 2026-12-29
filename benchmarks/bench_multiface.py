"""Plusieurs visages : combien en trouve-t-on, à quelle distance, et à quel coût ?

Usage : python -I bench_multiface.py <visages FairFace> <modèle blaze_face_short_range.tflite>

Des scènes 1280×720 sont composées de 1 à 12 vrais visages publics (toutes
teintes), de 40 à 130 px de large. Trois méthodes sont comparées :
  A. « 640 plein cadre » : image réduite à 640×360, un seul passage du
     Face Landmarker (ce que verrait l'application avec une caméra 640×480) ;
  B. « 1280 plein cadre » : un seul passage sur l'image entière ;
  C. « tuiles + recadrage » : détecteur de visages sur 6 tuiles qui se
     recouvrent, puis Face Landmarker sur un recadrage de CHAQUE visage.
Le détecteur de MediaPipe réduit son entrée à 128×128 : un petit visage dans
une grande image y disparaît. Les tuiles et les recadrages lui rendent sa taille.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from fatigue_guard.detector import ensure_face_model

W, H = 1280, 720
RNG = np.random.default_rng(1)
SIZES = (40, 60, 90, 130)
COUNTS = (1, 4, 8, 12)
FRAMES = 6


class Tools:
    def __init__(self, detector_model: Path):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        self.mp = mp
        buf = ensure_face_model().read_bytes()

        def landmarker(n):
            return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_buffer=buf),
                running_mode=vision.RunningMode.IMAGE, num_faces=n,
                min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
                output_face_blendshapes=True))

        self.many = landmarker(20)
        self.one = landmarker(1)
        self.detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=mpp.BaseOptions(model_asset_buffer=detector_model.read_bytes()),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.5))

    def image(self, rgb):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def faces_of(result):
    out = []
    for i, lms in enumerate(result.face_landmarks or []):
        pts = np.array([(p.x, p.y, p.z) for p in lms], np.float32)
        shapes = {c.category_name: c.score for c in result.face_blendshapes[i]}
        out.append((pts, shapes))
    return out


# ------------------------------------------------------------------ scènes
def person_tiles(tools, folder: Path, n=60):
    """Visages publics recadrés autour du visage (largeur du visage connue)."""
    tiles = []
    for path in sorted(folder.glob("*.jpg"))[: n * 3]:
        img = cv2.imread(str(path))
        res = tools.one.detect(tools.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        found = faces_of(res)
        if not found:
            continue
        pts = found[0][0]
        h, w = img.shape[:2]
        xs, ys = pts[:, 0] * w, pts[:, 1] * h
        fw = xs.max() - xs.min()
        cx, cy = xs.mean(), ys.mean()
        half = fw * 1.1
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        crop = img[y0:int(min(h, cy + half)), x0:int(min(w, cx + half))]
        if crop.shape[0] < 50 or crop.shape[1] < 50:
            continue
        tiles.append((crop, fw / crop.shape[1], (cx - x0) / crop.shape[1], (cy - y0) / crop.shape[0]))
        if len(tiles) >= n:
            break
    return tiles


def scene(tiles, count, face_w):
    """Image 1280×720 avec `count` visages de `face_w` px, sans chevauchement."""
    canvas = np.clip(RNG.normal(120, 18, (H, W, 3)), 0, 255).astype(np.uint8)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 3)
    cols = int(np.ceil(np.sqrt(count * W / H)))
    rows = int(np.ceil(count / cols))
    cells = [(c, r) for r in range(rows) for c in range(cols)]
    RNG.shuffle(cells)
    truth = []
    for k in range(count):
        crop, frac, fx, fy = tiles[RNG.integers(len(tiles))]
        scale = face_w / (frac * crop.shape[1])
        img = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        c, r = cells[k]
        cw, ch = W / cols, H / rows
        cx = int((c + 0.5) * cw + RNG.uniform(-0.15, 0.15) * cw)
        cy = int((r + 0.5) * ch + RNG.uniform(-0.15, 0.15) * ch)
        x0, y0 = cx - int(fx * img.shape[1]), cy - int(fy * img.shape[0])
        xa, ya = max(0, x0), max(0, y0)
        xb, yb = min(W, x0 + img.shape[1]), min(H, y0 + img.shape[0])
        if xb <= xa or yb <= ya:
            continue
        canvas[ya:yb, xa:xb] = img[ya - y0:yb - y0, xa - x0:xb - x0]
        truth.append((cx, cy))
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), truth


# ------------------------------------------------------------------ méthodes
def full_frame(tools, frame, scale):
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale != 1 else frame
    res = tools.many.detect(tools.image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    return [(float(p[:, 0].mean() * W), float(p[:, 1].mean() * H), sh) for p, sh in faces_of(res)]


def tiles_then_crops(tools, frame, timings):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    boxes = []
    tw, th = int(W / 2.5), int(H / 1.6)            # 3 × 2 tuiles qui se recouvrent
    for ty in np.linspace(0, H - th, 2).astype(int):
        for tx in np.linspace(0, W - tw, 3).astype(int):
            res = tools.detector.detect(tools.image(rgb[ty:ty + th, tx:tx + tw]))
            for d in res.detections:
                b = d.bounding_box
                boxes.append((tx + b.origin_x, ty + b.origin_y, b.width, b.height,
                              d.categories[0].score))
    keep = []
    for b in sorted(boxes, key=lambda b: -b[4]):     # fusion des doublons entre tuiles
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        if all(abs(cx - (k[0] + k[2] / 2)) > 0.5 * k[2] or abs(cy - (k[1] + k[3] / 2)) > 0.5 * k[3]
               for k in keep):
            keep.append(b)
    timings["détection"] += time.perf_counter() - t0
    out = []
    t1 = time.perf_counter()
    for x, y, bw, bh, _ in keep:
        half = max(bw, bh) * 1.0
        cx, cy = x + bw / 2, y + bh / 2
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(W, cx + half)), int(min(H, cy + half))
        crop = rgb[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
        found = faces_of(tools.one.detect(tools.image(crop)))
        if found:
            p, sh = found[0]
            out.append((x0 + float(p[:, 0].mean()) * (x1 - x0),
                        y0 + float(p[:, 1].mean()) * (y1 - y0), sh))
    timings["recadrages"] += time.perf_counter() - t1
    timings["visages"] += len(keep)
    return out


def recall(found, truth, face_w):
    hit = 0
    for tx, ty in truth:
        if any(abs(fx - tx) < 0.6 * face_w and abs(fy - ty) < 0.6 * face_w for fx, fy, _ in found):
            hit += 1
    return hit / max(1, len(truth))


def main(folder, detector_model):
    tools = Tools(Path(detector_model))
    tiles = person_tiles(tools, Path(folder))
    print(f"{len(tiles)} visages sources\n")
    print(f"{'visage':>7}{'nb':>4} | {'640 plein cadre':>17} | {'1280 plein cadre':>18} | "
          f"{'tuiles + recadrage':>20} | yeux ouverts lus fermés (C)")
    for face_w in SIZES:
        for count in COUNTS:
            res = {k: [] for k in "ABC"}
            ms = {k: 0.0 for k in "ABC"}
            timings = {"détection": 0.0, "recadrages": 0.0, "visages": 0}
            closed_reads = []
            for _ in range(FRAMES):
                frame, truth = scene(tiles, count, face_w)
                for key, fn in (("A", lambda: full_frame(tools, frame, 0.5)),
                                ("B", lambda: full_frame(tools, frame, 1.0)),
                                ("C", lambda: tiles_then_crops(tools, frame, timings))):
                    t0 = time.perf_counter()
                    found = fn()
                    ms[key] += (time.perf_counter() - t0) * 1000 / FRAMES
                    res[key].append(recall(found, truth, face_w))
                    if key == "C":
                        closed_reads += [(s.get("eyeBlinkLeft", 0) + s.get("eyeBlinkRight", 0)) / 2
                                         >= 0.5 for _, _, s in found]
            cells = [f"{np.mean(res[k]) * 100:5.0f} % {ms[k]:6.0f} ms" for k in "ABC"]
            fc = f"{np.mean(closed_reads) * 100:4.1f} %" if closed_reads else "—"
            print(f"{face_w:>5}px{count:>4} | {cells[0]:>17} | {cells[1]:>18} | {cells[2]:>20} | {fc}")
        per_face = timings["recadrages"] / max(1, timings["visages"]) * 1000
        print(f"         (C) détection sur tuiles {timings['détection'] / (FRAMES * len(COUNTS)) * 1000:.0f} ms "
              f"par image · recadrage {per_face:.1f} ms par visage")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
