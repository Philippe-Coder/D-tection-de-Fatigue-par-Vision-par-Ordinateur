"""Extrait un échantillon de FairFace (CC BY 4.0) en JPEG, par groupe déclaré.

Usage (dans un environnement qui a pyarrow, pas celui de l'application) :
    python -I fairface_extract.py <validation.parquet> <dossier de sortie> <n par groupe>

Fichier source : https://huggingface.co/datasets/HuggingFaceM4/FairFace (1.25/validation).
L'étiquette du jeu ne sert qu'à équilibrer l'échantillon, avec deux fois plus
de personnes noires que de chaque autre groupe ; les résultats sont ensuite
rangés par teinte de peau MESURÉE (angle ITA, voir bench_image.py).
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

src, out, per = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
table = pq.read_table(src)
out.mkdir(parents=True, exist_ok=True)
images = table.column("image").to_pylist()
races = table.column("race").to_pylist()
# Les noms des classes sont dans les métadonnées du jeu quand l'étiquette est un entier.
features = json.loads(table.schema.metadata.get(b"huggingface", b"{}") or b"{}")
classes = (features.get("info", {}).get("features", {}).get("race", {}).get("names")
           or [str(i) for i in range(10)])
counts: dict[str, int] = {}
for img, race in zip(images, races):
    name = classes[race] if isinstance(race, int) else str(race)
    quota = per * 2 if name.lower().startswith("black") else per
    if counts.get(name, 0) >= quota:
        continue
    counts[name] = counts.get(name, 0) + 1
    data = img["bytes"] if isinstance(img, dict) else img
    (out / f"{name.replace(' ', '_')}_{counts[name]:04d}.jpg").write_bytes(data)
print(counts)
