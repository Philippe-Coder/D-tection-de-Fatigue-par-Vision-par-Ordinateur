# Banc de robustesse de l'image

Ce banc mesure ce que deviennent la détection du visage et la lecture des yeux quand l'image se dégrade, **séparément pour chaque teinte de peau**. Chaque réglage de `fatigue_guard/quality.py` vient de ces mesures, pas d'une intuition.

Aucune image de l'utilisateur n'est utilisée : uniquement des photos publiques, traitées hors de l'application.

## Données

| Source | Contenu | Licence |
|---|---|---|
| [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace), partie validation, version 1.25 | 480 visages aux yeux ouverts, dont 120 de personnes noires (deux fois plus que pour chaque autre groupe) | CC BY 4.0 |
| Wikimedia Commons, catégories « Closed eyes » et « Sleeping people » | Visages aux yeux fermés | licences libres Commons |

Les résultats sont rangés par **teinte de peau mesurée** sur les joues : l'angle ITA, mesure utilisée en dermatologie et dans les études d'équité. La teinte est « foncée » sous −30°, « brune » de −30 à 10°, et « claire » au-delà. L'étiquette du jeu de données sert uniquement à équilibrer l'échantillon.

**Limite connue** : les photos libres de personnes à peau foncée **aux yeux fermés** manquent. Aucune n'a pu être retenue. Le banc mesure donc les fausses alarmes sur les peaux foncées (yeux ouverts lus comme fermés), mais pas encore la détection des fermetures. Le test guidé de l'application (`fatigue-guard evaluate`) reste la meilleure source pour ce cas.

## Méthode

1. Chaque photo devient une image de webcam 640×480, avec un visage d'environ 180 px de large.
2. Seules les photos dont la lecture « propre » correspond à l'état attendu sont gardées (yeux ouverts sous 0,30, fermés au-dessus de 0,50).
3. Des dégradations **physiques** sont appliquées :
   - **peu de lumière** : moins de photons, bruit de photons et de lecture du capteur, gain automatique plafonné à ×4, compression MJPEG ;
   - **flou** de mise au point et **bougé** ;
   - **visage lointain**.
4. Pour chaque teinte, le banc mesure :
   - le visage trouvé ;
   - l'erreur des points du visage ;
   - les yeux ouverts lus comme fermés ;
   - les yeux fermés vus ;
   - les mesures de qualité de l'application.

## Reproduire

```powershell
# Photos aux yeux fermés (Wikimedia, rythme limité : quelques minutes)
python -I benchmarks/fetch_faces.py <dossier>/faces
# FairFace : télécharger 1.25/validation (parquet), puis, dans un environnement avec pyarrow :
python -I benchmarks/fairface_extract.py validation.parquet <dossier>/fairface 60

python -I benchmarks/bench_image.py <dossier>/fairface <dossier>/faces/fermes bench.json
python -I benchmarks/bench_image.py <dossier>/fairface <dossier>/faces/fermes bench_app.json --denoise=1.0
python -I benchmarks/compare.py bench.json bench_app.json
python -I benchmarks/study_lowlight.py <dossier>/fairface <dossier>/faces/fermes
python -I benchmarks/validate_quality.py <dossier>/fairface <dossier>/faces/fermes
```

## Résultats (décembre 2026)

### 1. Le biais des anciennes règles

| En lumière normale | Peau foncée | Peau brune | Peau claire |
|---|---|---|---|
| « Image trop sombre » (ancienne règle : luminosité moyenne < 60) | **32 %** | 5,5 % | 0 % |
| « Contre-jour » devant un mur clair, visage bien éclairé (ancienne règle) | **100 %** | 99 % | 56 % |

La luminosité du visage dépend de la peau autant que de l'éclairage. Ces deux règles ont été remplacées.

### 2. Faible lumière : la réduction de bruit, pas l'éclaircissement

Visage trouvé :

| Lumière | Peau | Sans traitement | Éclaircissement (CLAHE + gamma) | Réduction de bruit 2×2 (retenue) |
|---|---|---|---|---|
| ÷8 | foncée | 81 % | 64 % | **95 %** |
| ÷16 | foncée | 57 % | 34 % | **80 %** |
| ÷16 | brune | 92 % | 71 % | **97 %** |
| ÷33 | foncée | 22 % | 4 % | **57 %** |
| ÷33 | brune | 57 % | 24 % | **90 %** |
| ÷33 | claire | 89 % | 70 % | **98 %** |

- La réduction de bruit coûte 0,5 ms par image. Elle ne dégrade pas la lecture des yeux en lumière normale : pour les peaux foncées, les yeux ouverts lus comme fermés passent de 2,2 % à 1,1 %.
- L'éclaircissement fait **pire** : il amplifie le bruit autant que le visage.
- Un débruitage « haut de gamme » (non-local) prend 900 ms par image, sans faire mieux.

### 3. Les nouvelles règles, vérifiées sur les mêmes visages

Problème signalé, par teinte : la situation est détectée là où elle doit l'être, et rien n'est signalé en lumière normale.

| Situation | Peau foncée | Peau brune | Peau claire |
|---|---|---|---|
| Lumière normale : « trop sombre » | **0 %** | 0 % | 0 % |
| Mur clair, visage éclairé : « contre-jour » | **0 %** | 0 % | 0 % |
| Mur clair, visage éclairé : « image floue » | 2 % | 1 % | 1 % |
| Contre-jour fort : « contre-jour » | 85 % | 85 % | 89 % |
| Contre-jour léger : « contre-jour » | 55 % | 48 % | 60 % |
| Flou fort (5 px) : « image floue » | 74 % | 83 % | 83 % |
| Lumière ÷16 : « trop sombre » | 60 % | 52 % | 35 % |

Les principes retenus :
- **L'obscurité se juge sur le bruit de l'image.** Il vaut environ 0,3 en lumière normale pour toutes les peaux, et monte quand la caméra amplifie faute de lumière.
- **Le contre-jour et le flou se jugent par rapport à la personne elle-même** : son visage devient nettement plus sombre ou moins net que d'habitude pendant la session.
- **La netteté se mesure sur l'intérieur du visage seul.** Le contraste entre un mur clair et une peau foncée faussait la première version : 35 % de faux « flou », ramenés à 2 %.

### 4. Ce que le banc a aussi montré

- **Mouvement** : avec un bougé de 15 px, 5 à 9 % des yeux ouverts sont lus comme fermés.
- **Distance** : en dessous d'environ 80 px de large, le visage n'est presque plus trouvé, quelle que soit la teinte.
- **Images dégradées** : la lecture des yeux y **rate** des fermetures (yeux fermés vus : 54 % avec un flou de 5 px, pour les peaux claires) mais ne crée presque pas de fausses alarmes. D'où le mode dégradé : les règles des yeux restent actives, et la détection des hochements par la seule forme du mouvement s'y ajoute en renfort.
