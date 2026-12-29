"""Compare deux résultats du banc (sans / avec correction)."""
import json
import sys

a = json.load(open(sys.argv[1], encoding="utf-8"))
b = json.load(open(sys.argv[2], encoding="utf-8"))


def p(v):
    return "    —" if v is None else f"{v * 100:5.1f}"


print(f"{'condition':<16}{'peau':<8}{'visage':>8}{'→':>3}{'':>6}{'yeux ouverts lus fermés':>26}{'→':>3}")
for c in a:
    if not (c.startswith("lumière") or c == "référence" or c.startswith("flou") or c.startswith("bougé")):
        continue
    for t in a[c]:
        x, y = a[c][t], b[c][t]
        print(f"{c:<16}{t:<8}{p(x['detect']):>8}{'→':>3}{p(y['detect']):>6}"
              f"{p(x['false_closed']):>26}{'→':>3}{p(y['false_closed']):>6}")
