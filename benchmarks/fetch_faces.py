"""Télécharge des photos publiques de visages (Wikimedia Commons) pour les mesures.

Usage : python -I fetch_faces.py <dossier de sortie>
Deux sous-dossiers : ouverts/ et fermes/, d'après la catégorie Commons.
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "eye-state-benchmark/1.0 (research script)"}
CATEGORIES = {
    "fermes": ["Category:Closed eyes", "Category:Sleeping women", "Category:Sleeping men",
               "Category:People with closed eyes"],
    "ouverts": ["Category:Headshots", "Category:Portrait photographs of women",
                "Category:Portrait photographs of men", "Category:Passport photos"],
}
PER_CLASS = 90


def fetch(url):
    """GET poli : en cas de refus pour excès de requêtes (429), on attend et on réessaie."""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            wait = int(exc.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
            time.sleep(min(wait, 60))
    raise RuntimeError("trop de refus 429")


def api(params):
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    return json.loads(fetch(url))


def files_in(category, limit=200):
    out, cont = [], {}
    while len(out) < limit:
        data = api({"action": "query", "generator": "categorymembers", "gcmtitle": category,
                    "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo",
                    "iiprop": "url|mime", "iiurlwidth": 800, **cont})
        for page in (data.get("query", {}).get("pages", {}) or {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            if info.get("mime") in ("image/jpeg", "image/png") and info.get("thumburl"):
                out.append((page["title"], info["thumburl"]))
        if "continue" not in data:
            break
        cont = data["continue"]
    return out


def main(root: Path):
    for label, cats in CATEGORIES.items():
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        seen, n = set(), len(list(folder.glob("*.jpg")))
        for cat in cats:
            for title, url in files_in(cat):
                if n >= PER_CLASS or url in seen:
                    continue
                seen.add(url)
                try:
                    data = fetch(url)
                except Exception as exc:  # noqa: BLE001
                    print("échec", title, exc)
                    continue
                (folder / f"{n:03d}.jpg").write_bytes(data)
                n += 1
                time.sleep(1.5)
        print(label, n)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
