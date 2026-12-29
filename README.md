# Fatigue Guard — Détection de fatigue et de distraction par vision par ordinateur

Fatigue Guard surveille votre visage avec la webcam et vous alerte quand vous vous endormez, que vous fatiguez ou que votre attention décroche. Tout le traitement se fait sur votre machine : **aucune image n'est envoyée**, et aucune n'est enregistrée, sauf si vous activez vous-même le modèle des yeux personnel (facultatif, voir plus bas).

- Tableau de bord graphique moderne : accueil centré sur votre état, détails en temps réel, historique, réglages
- Alarme plein écran en cas d'endormissement, qui sonne jusqu'à votre réveil : elle s'arrête quand vous rouvrez les yeux, ou sur « Je suis réveillé »
- Mini-fenêtre flottante, pause programmée, pause guidée 20-20-20, mode discret sans vidéo
- Mode terminal et mode discret dans la zone de notification
- Extension VS Code qui affiche votre vigilance dans la barre d'état
- Extension de navigateur (Chrome, Edge) avec badge de vigilance et notifications
- Cinq profils : bureau, conduite, confort visuel, étude, examen

---

## Ce qui est surveillé

| Zone | Signal | Ce que cela révèle |
|---|---|---|
| Yeux | fermeture prolongée | micro-sommeil (alarme immédiate) |
| Yeux | part du temps yeux fermés sur 1 min (PERCLOS) | somnolence qui s'installe |
| Yeux | fréquence et durée des clignements | fatigue, fatigue visuelle |
| Bouche | bâillements (ouverture maintenue, pas la parole) | fatigue |
| Bouche et mains | main devant la bouche quelques secondes, avec le menton qui descend ou les yeux qui se plissent | bâillement caché (compté comme un bâillement) ; la main posée pour réfléchir ne compte pas |
| Yeux | lunettes de soleil (zone des yeux sombre et uniforme) | les yeux ne sont plus lisibles : bandeau d'avertissement, la surveillance s'appuie sur la tête et les bâillements |
| Tête | inclinaison vers le bas | tête qui tombe, lecture prolongée |
| Tête | hochement : chute rapide vers l'avant, yeux fermés, puis redressement brusque | la tête « pique du nez », premier signe d'endormissement (alarme s'il se répète, ou dès le premier en conduite) |
| Mains | téléphone tenu devant la caméra (détecteur d'objets) | distraction ; alarme en conduite et en examen |
| Tête | basculée en arrière, penchée sur l'épaule | posture de sommeil ; alarme si elle est marquée, tenue et immobile |
| Tête | visage perdu juste après une chute de tête ou des yeux fermés | affaissement hors du champ (alarme, et non « Absent ») |
| Tête et regard | rotation, regard latéral | distraction |
| Visage | absence, plusieurs visages | départ, autre personne (examen) |
| Position | distance à l'écran | confort visuel |

Ces signaux sont combinés en un **score de vigilance de 0 à 100** et un état : *Attentif*, *Distrait*, *Fatigue*, *Somnolence* ou *Absent*. Une calibration de 5 secondes au démarrage adapte les seuils à votre visage.

## Profils

| Profil | Clé | Comportement |
|---|---|---|
| Travail au bureau | `bureau` | somnolence, rappel de pause toutes les 45 min, tolérant sur les regards hors écran ; simple information après 20 s de téléphone |
| Conduite | `conduite` | alarme dès 0,8 s d'yeux fermés, 2 s de regard hors de la route, tête qui tombe ou pique du nez, 1,5 s de téléphone en main |
| Confort visuel | `ecran` | clignements, distance à l'écran, règle 20-20-20 (le téléphone n'est pas recherché) |
| Étude / concentration | `etude` | signale quand l'attention quitte le support, dont le téléphone après 8 s |
| Examen | `examen` | regard hors écran, absence, présence d'une autre personne, téléphone visible 2 s |

### Plusieurs personnes (mode supervision)

**Réglages → Surveillance → Personnes surveillées → Plusieurs personnes** : chaque visage visible est suivi et analysé **séparément** (salle d'étude, examen, poste de surveillance). Le changement est pris en compte au démarrage suivant de la surveillance. Par défaut, Fatigue Guard surveille une seule personne : la plus proche de la caméra.

- **Indépendance** : chaque personne a sa propre calibration, ses compteurs et ses alarmes. Ce qui arrive à l'une ne touche jamais les autres.
- **Choisir qui est surveillé** : le panneau *Personnes* de l'accueil affiche, pour chacune, son état, sa vigilance et la précision possible. Une case à cocher active ou suspend sa surveillance ; *Afficher* la met en grand sur l'accueil ; *Renommer* lui donne un nom (« Poste 3 »).
- **Même de loin** : le détecteur de visages de MediaPipe réduit l'image à 128×128 pixels, si bien qu'un visage lointain y disparaît. Mesuré sur des scènes de vrais visages publics en 1280×720 :

  | Largeur du visage | Image entière, d'un seul passage | Par tuiles, puis recadrage de chaque visage (retenu) |
  |---|---|---|
  | 60 px | 0 % trouvés | **93 à 100 %** |
  | 90 px | 0 % | **100 %** |
  | 130 px | 11 à 48 % | **97 à 100 %** |

  En mode supervision, la caméra est ouverte en 1280×720. L'image est découpée en 6 tuiles qui se recouvrent, une fois par seconde, pour trouver les nouveaux visages. Chaque personne est ensuite suivie sur un recadrage de son propre visage.
- **Précision affichée pour chaque personne** :
  - *complète* à partir de 90 px de large ;
  - *réduite* de 60 à 90 px : les yeux y sont lus « fermés » à tort dans 7 à 11 % des images, et le renfort par les mouvements de la tête est activé ;
  - *trop loin pour les yeux* en dessous de 60 px.
- **Temps de calcul partagé** : suivre une personne coûte environ 20 à 40 ms par image sur un processeur ordinaire. Les personnes sont donc analysées **à tour de rôle**, sans descendre sous environ 8 images par seconde au total. Avec beaucoup de personnes, chacune est vue quelques fois par seconde : c'est assez pour les yeux fermés longtemps, la tête qui tombe, l'absence et le regard détourné, mais pas pour compter les clignements.
- **Une personne qui sort du champ** puis revient à la même place dans les 2 minutes retrouve son numéro et son analyse. Il n'y a **aucune reconnaissance faciale** : rien n'est conservé après la session.
- **Alertes** : elles portent le nom de la personne (« Personne 2 — yeux fermés depuis 2,0 s »). L'alarme d'endormissement sonne, fait clignoter la vidéo et envoie une notification, mais ne couvre pas l'écran : c'est quelqu'un d'autre qui s'endort.
- **Accord des personnes** : informez les personnes filmées et obtenez leur accord. Au travail, à l'école ou en examen, la surveillance par caméra est encadrée par la loi (RGPD en Europe). Un rappel s'affiche à l'activation du mode.

### Images difficiles : pénombre, flou, contre-jour

Fatigue Guard est conçu pour fonctionner aussi bien pour toutes les couleurs de peau. Chaque règle ci-dessous a été mesurée sur 480 visages publics (FairFace), en majorité de personnes noires, avec des résultats séparés par teinte de peau mesurée. La méthode et tous les chiffres sont dans [`benchmarks/`](benchmarks/README.md).

- **La lumière n'est jamais jugée sur la luminosité du visage**, qui dépend de la peau autant que de l'éclairage. L'ancienne règle signalait « image trop sombre » pour 32 % des visages à peau foncée en lumière normale, et « contre-jour » pour 100 % de ceux placés devant un mur clair. Désormais :
  - l'obscurité se juge sur le **bruit** de l'image : la caméra amplifie quand la lumière manque, quelle que soit la peau ;
  - le contre-jour et le flou se jugent **par rapport à vous** : votre visage devient nettement plus sombre ou moins net qu'en début de session ;
  - la surexposition se juge sur la part de pixels saturés.

  Résultat mesuré, en lumière normale : 0 % de faux « trop sombre » et 0 % de faux « contre-jour », pour toutes les teintes.
- **Réduction de bruit dans la pénombre** : dès que l'image est bruitée, une réduction de bruit légère (0,5 ms) est appliquée avant l'analyse. La vidéo affichée reste l'image d'origine. Dans le noir (lumière ÷16), le visage est trouvé 80 % du temps au lieu de 57 % pour les peaux foncées. Un éclaircissement de l'image a été testé et écarté : il faisait pire.
- **Mode dégradé** : quand l'image est sombre, floue ou le visage trop loin, la lecture des yeux devient moins fiable. Elle manque surtout des fermetures, et ne crée presque pas de fausses alarmes. Les règles des yeux restent donc actives, et la détection des hochements par la seule forme du mouvement (chute puis sursaut) s'y ajoute en renfort. Le bandeau le dit.
- **Caméra lente** : sous 12 images par seconde, un clignement de 100 ms peut tomber entre deux images. La durée et la fréquence des clignements ne comptent alors plus dans le score de fatigue ; les fermetures longues, si.
- **Limite connue** : faute de photos libres de personnes à peau foncée aux yeux fermés, la détection des **fermetures** n'a pas encore pu être mesurée pour ces teintes. Le test guidé (`fatigue-guard evaluate`) le permet sur vous.

### Lunettes de soleil et main devant la bouche

- **Lunettes de soleil** : derrière des verres teintés, MediaPipe croit les yeux ouverts, si bien qu'un endormissement passerait inaperçu. Fatigue Guard compare la zone des yeux à la peau du visage : un œil nu, même sombre, garde du contraste (blanc de l'œil, iris, cils), alors qu'un verre teinté est sombre **et** uniforme. Au bout de 2 s, un bandeau prévient que les yeux ne sont plus surveillés. Les règles des yeux sont alors suspendues, et les hochements sont reconnus à leur forme : la tête tombe, puis se relève en sursaut. Quand on retire les lunettes, la référence des yeux est reprise en 3 s si la calibration avait été faite avec. La bascule n'a jamais lieu pendant une fermeture des yeux en cours, pour ne jamais couper une alarme. Sur des photos publiques, 24 paires de lunettes sombres sont reconnues et il n'y a aucun faux positif sur 105 visages (yeux nus, yeux fermés, lunettes de vue, mains sur le visage). Les verres miroir, qui reflètent la scène, ne sont pas reconnus.
- **Main devant la bouche** : le modèle Hand Landmarker de MediaPipe cherche les mains trois fois par seconde, sur un recadrage autour de la bouche. Un bâillement caché est compté si la main couvre la bouche entre 1,5 et 8 s et que l'un de ces indices apparaît : le menton qui descend (le maillage du visage le suit même sous la main), la bouche encore lisible entre les doigts, ou les yeux qui se plissent. Une toux est trop brève pour compter ; une main posée pour réfléchir ne montre aucun de ces indices.

La détection du téléphone se coupe dans **Réglages → Surveillance** (ou avec `--no-phone`). Elle utilise le modèle EfficientDet-Lite0 de MediaPipe, entraîné sur COCO, dont on ne garde que la classe « téléphone portable ». Elle tourne trois fois par seconde dans un fil séparé (environ 35 ms par image sur un processeur), sans ralentir l'analyse des yeux. Comme le visage, l'image est analysée en mémoire puis oubliée.

### Apprendre de vos retours

Sous chaque alerte, deux liens : **Fausse alerte** et **C'était juste**. Après quelques réponses, Fatigue Guard ajuste ses seuils de distraction à votre façon de travailler. Tout se passe sur votre PC : rien n'est envoyé, aucune image n'est gardée.

- **Ce qui s'ajuste**, pour chaque profil séparément : l'angle de tête et le décalage du regard à partir desquels le regard est jugé « détourné », l'angle de « tête baissée », les délais avant les alertes « téléphone » et « visage absent », et le niveau d'ouverture de la bouche qui compte comme bâillement.
- **Comment** : chaque alerte garde les mesures du moment, par exemple l'angle de la tête. Pour les angles, une régression logistique à une variable estime l'angle à partir duquel vos alertes sont « justes ». Deux observations fictives représentent le réglage d'usine, si bien qu'avec peu de réponses on reste près de lui. Pour les délais, c'est la part de fausses alertes, estimée prudemment, qui allonge le délai.
- **Garde-fous** :
  - rien ne bouge avant 5 réponses pour un même réglage ;
  - un seuil peut seulement s'assouplir, et jamais au-delà d'une limite fixe (+35 % au plus pour un angle, délai doublé au plus) ;
  - les alarmes d'endormissement (micro-sommeil, hochements, somnolence) ne sont **jamais** assouplies : « Ce n'était pas un endormissement » est noté, mais ne change rien ;
  - les profils **Conduite** et **Examen** sont verrouillés.
- **Ressenti en fin de session** : après au moins 10 minutes de surveillance, l'accueil demande, facultativement, comment vous vous sentiez. Il s'agit de l'échelle de somnolence de Karolinska. Si vous vous êtes dit somnolent au moins 3 fois alors que le score de fatigue restait bas, le score devient plus sensible pour vous (×1,3 au plus). Se dire en forme ne le rend jamais moins sensible.
- **Voir et oublier** : **Réglages → Apprentissage** liste ce qui a été appris (« Regard détourné (tête tournée) (bureau) : 28° → 34.2° · 8 retours (6 fausses) »). Le bouton **Tout oublier** efface tout, repères personnels compris. En ligne de commande : `fatigue-guard learn` et `fatigue-guard learn reset`. Les retours sont dans `~/.fatigue_guard/history.db` (tables `feedback` et `self_reports`).

### Journal de diagnostic

Pour corriger les fausses alertes sur **votre** usage réel (votre caméra, votre façon de vous asseoir, les gens autour de vous), activez **Réglages → Apprentissage → Journal de diagnostic**. Il est désactivé par défaut.

- **Pendant la surveillance**, chaque image analysée donne une ligne de **chiffres** : angles de la tête, lecture des yeux et de la bouche, qualité de l'image, état et alertes. Vos clics *Fausse alerte* / *C'était juste* y sont notés à l'instant de l'alerte, ainsi que les recalibrages, les coupures de caméra et les arrêts de l'alarme au réveil. **Aucune image n'est enregistrée.**
- **Fichiers** : `~/.fatigue_guard/diagnostics/diagnostic_<date>.csv`, environ 15 Mo par heure. Les 20 derniers sont gardés.
- **Usage** : un journal se rejoue tel quel dans l'analyse. On voit ainsi pourquoi une alerte s'est déclenchée, et l'on vérifie qu'une correction la supprime sur vos vraies données, sans refaire la scène devant la caméra.

### Repères personnels

La calibration de 5 s du début de session prend vos yeux, votre tête et votre bouche comme référence. Si vous démarrez déjà fatigué, en parlant ou avec des lunettes de soleil, cette référence est faussée pour toute la session. Fatigue Guard retient donc aussi vos repères habituels, d'une session à l'autre.

- **Ce qui est retenu** : le niveau de vos yeux au repos, la distance nez-menton bouche fermée, la durée et la fréquence habituelles de vos clignements. Ces mesures ne sont prises que pendant les **moments calmes** : attentif, peu de fatigue, tête droite, bouche au repos, yeux visibles. Ainsi la fatigue n'est jamais apprise comme si c'était la normale.
- **Comment** : une session compte si elle a au moins 2 minutes de calme. Les premières sessions sont moyennées, puis chaque nouvelle session ne pèse plus que 20 %. Une session trop différente de vos habitudes (autre éclairage, autre personne) est ignorée. Un repère sert à partir de **3 sessions**.
- **Un portrait par caméra**, résolution et mode de mesure des yeux : la webcam du bureau et celle de la voiture ne donnent pas les mêmes valeurs.
- **À quoi il sert** :
  - la référence des yeux ne peut pas être plus « fermée » que votre habitude (+0,05 au plus) ; démarrer les yeux mi-clos ne retarde donc plus l'alarme ;
  - avec des lunettes de soleil dès le départ, la référence des yeux vient du portrait ;
  - si vous parlez pendant la calibration, la référence du menton reste la vôtre, et le bâillement caché derrière la main reste détecté ;
  - la durée « normale » d'un clignement et la fréquence en dessous de laquelle on vous rappelle de cligner se règlent sur vous, dans des bornes étroites. Ce dernier réglage ne s'applique jamais en conduite ni en examen.
- Le portrait **ne rend jamais la détection d'endormissement moins sensible**. Le test guidé (`fatigue-guard evaluate`) ne l'utilise pas et ne l'enrichit pas.
- **Voir et oublier** : comme les retours, dans **Réglages → Apprentissage** (interrupteur « Repères personnels », bouton **Tout oublier**) et avec `fatigue-guard learn`. Table `portraits` de `history.db`.

### Modèle des yeux personnel (facultatif)

Le CNN des yeux a appris sur les yeux d'autres personnes. Sur vous, avec votre caméra et votre éclairage, il peut se tromper. Vous pouvez lui apprendre vos yeux. C'est la **seule** fonction qui garde des images, et elle est désactivée tant que vous ne la lancez pas.

```powershell
fatigue-guard evaluate --collect-eyes   # test guidé (2 min) qui garde de petites images de vos yeux
fatigue-guard eyes                      # images collectées, modèle adopté ou non
fatigue-guard eyes train                # réentraîne sur toutes les collectes
fatigue-guard eyes delete               # efface images et modèle personnel
```

- **Collecte** : pendant le test guidé, chaque pose dit si vos yeux sont ouverts ou fermés, ce qui étiquette les images automatiquement. Les images font 32×32 pixels, en niveaux de gris, deux yeux tous les dixièmes de seconde. Les poses ambiguës (bâillement, lunettes de soleil) sont écartées, ainsi qu'un clignement pendant une pose « yeux ouverts » ou un œil entrouvert pendant une pose « yeux fermés ». Les images restent dans `~/.fatigue_guard/personnel/` et ne quittent jamais le PC.
- **Apprentissage** : le réseau n'est pas réentraîné en entier, ce qui demanderait PyTorch. Le CNN général sert d'extracteur : 128 caractéristiques par œil. Une régression logistique, en NumPy, apprend à partir de ces caractéristiques et de l'avis du CNN général, en quelques secondes. Sa force de régularisation est choisie par une validation interne sur les seules images d'apprentissage.
- **Validation** : des images sont mises de côté pour le contrôle. C'est la collecte la plus récente s'il y en a plusieurs, sinon la fin de chaque pose. Deux images voisines dans le temps se ressemblent trop pour qu'un tirage au hasard soit honnête.
- **Adoption** : le modèle personnel n'est adopté que s'il obtient au moins 1 point de bonnes réponses de plus que le modèle général sur ces images, **sans jamais reconnaître moins d'yeux fermés**. Sinon, le modèle général reste en place.
- **Simulation sur des données publiques** (MRL Eye, avec des personnes que le modèle général n'a jamais vues) : sur 5 personnes, le modèle personnel est adopté 2 fois. Les bonnes réponses passent de 85,0 à 88,5 % pour l'une, et de 78,9 à 87,1 % pour l'autre (yeux fermés reconnus : de 61 à 89 %). Il est refusé 3 fois, dont une où il aurait nettement dégradé les résultats.
- Le modèle personnel ne vaut que pour le CNN avec lequel il a été appris. Si ce CNN change, le modèle général reprend la main.
- **Effacement** : `fatigue-guard eyes delete`, ou **Réglages → Apprentissage → Supprimer mes images d'yeux**. Quand des images d'yeux sont présentes, la barre latérale l'indique.

> **Conduite** : Fatigue Guard est une aide, pas un dispositif de sécurité homologué. Au moindre signe de somnolence, arrêtez-vous.
>
> **Examen** : n'utilisez ce profil qu'avec l'accord de la personne surveillée.

---

## Installation

### Avec l'installateur Windows (recommandé)

**[⬇ Télécharger la dernière version](https://github.com/Philippe-Coder/D-tection-de-Fatigue-par-Vision-par-Ordinateur/releases/latest)**, puis lancez `FatigueGuard-Setup-<version>.exe`. Aucun prérequis : Python, les modèles et toutes les bibliothèques sont inclus, rien n'est téléchargé au premier lancement.

- **Sans droits administrateur** : l'installation se fait pour votre compte (`%LOCALAPPDATA%\Programs\Fatigue Guard`). L'assistant propose aussi une installation pour tous les utilisateurs.
- **Options** : raccourci sur le bureau, démarrage avec Windows, commande `fatigue-guard` dans le terminal (cochée par défaut).
- **Mise à jour** : lancez simplement la nouvelle version par-dessus. L'application ouverte est fermée proprement (caméra libérée, session enregistrée), et vos réglages et votre historique sont conservés.
- **Désinstallation** : *Paramètres → Applications*. Elle retire le démarrage automatique et l'entrée du PATH, puis vous demande si vous voulez aussi supprimer vos données (`~/.fatigue_guard`), avec *Non* comme réponse par défaut.
- **Installation silencieuse** (parc informatique) : `FatigueGuard-Setup-<version>.exe /VERYSILENT /TASKS="startup,addtopath"`.

> **Avertissement SmartScreen** : l'installateur n'est pas encore signé numériquement, donc Windows affiche « Windows a protégé votre ordinateur » au premier lancement. Cliquez sur *Informations complémentaires*, puis *Exécuter quand même*. Le fichier `.sha256` publié à côté permet de vérifier son intégrité : `Get-FileHash FatigueGuard-Setup-<version>.exe`.

Vérifiez l'installation, sans caméra : `fatigue-guard selftest`.

### Depuis les sources

Prérequis : **Python 3.10 à 3.12** (version officielle de python.org) et une webcam.

```powershell
git clone https://github.com/Philippe-Coder/D-tection-de-Fatigue-par-Vision-par-Ordinateur.git
cd D-tection-de-Fatigue-par-Vision-par-Ordinateur
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e . -c requirements/constraints.txt
```

`requirements/constraints.txt` fixe les versions exactes avec lesquelles Fatigue Guard est testé et construit. Sans lui, pip prend les dernières versions disponibles, qui peuvent se comporter autrement.

Sous Linux ou macOS : `python3 -m venv .venv && source .venv/bin/activate && pip install -e .`

Au premier lancement, les modèles du visage, du téléphone et des mains (4 à 8 Mo chacun) sont téléchargés une seule fois dans `~/.fatigue_guard/models`. Hors ligne, la surveillance démarre quand même, sans les détecteurs manquants.

Vérifiez que tout fonctionne :

```powershell
fatigue-guard doctor
```

## Utilisation

```powershell
fatigue-guard                              # tableau de bord graphique
fatigue-guard gui --profile conduite --start
fatigue-guard gui --minimized              # discret, dans la zone de notification
fatigue-guard run --profile etude          # dans le terminal, sans fenêtre
fatigue-guard evaluate                     # test guidé posture par posture (2 min)
fatigue-guard stats                        # historique des sessions
fatigue-guard profiles                     # liste des profils
fatigue-guard learn                        # ce qui a été appris de vos retours (reset : oublier)
fatigue-guard eyes                         # modèle des yeux personnel (train, delete)
fatigue-guard selftest                     # vérifie l'installation, sans caméra
fatigue-guard quit                         # ferme l'application ouverte
```

Options communes à `gui` et `run` : `--profile`, `--camera N`, `--no-sound`, `--no-cnn`, `--port`. Sans `--profile` ni `--camera`, ce sont les valeurs choisies dans les réglages qui s'appliquent.

### Premier lancement

Un assistant de cinq étapes vous accueille : présentation, choix de votre usage (profil), **test de la caméra et de l'éclairage** en direct (visage détecté, pièce assez éclairée, bonne distance, visage centré, avec un conseil pour chaque problème), préférences (thème, sons, alarme, démarrage avec Windows), puis démarrage. On peut le passer, et le relancer à tout moment depuis *Réglages → Système*.

### Le tableau de bord

| Page | Contenu |
|---|---|
| **Accueil** | votre état en un coup d'œil (score, phrase claire), bouton Démarrer / Arrêter, Pause, Recalibrer, aperçu caméra, dernières alertes |
| **Détails** | courbes de la dernière minute, toutes les mesures (yeux, clignements, bâillements, tête, distance…), journal des alertes |
| **Historique** | sur 7, 30 ou 90 jours : vigilance moyenne par jour, heures où la fatigue apparaît, bilan et tableau des sessions |
| **Réglages** | profil, caméra, sons et volume, alarme plein écran, notifications, durée des pauses, mode discret, mini-fenêtre, démarrage avec Windows |

Raccourcis : `Ctrl+1` à `Ctrl+4` pour changer de page.

- **Alarme plein écran** : quand vous vous endormez (yeux fermés, tête qui tombe ou basculée), une alarme couvre l'écran et sonne en boucle jusqu'à votre réveil. Elle s'arrête d'elle-même quand vous **rouvrez les yeux et les gardez ouverts 3 s** (un compte à rebours s'affiche), indispensable au volant. Un battement de paupières ne suffit pas, et si vos yeux se referment, elle repart dans les 2,5 s. Vous pouvez aussi cliquer sur *Je suis réveillé* ou appuyer sur Entrée. Le réglage *Arrêter l'alarme au réveil* permet d'exiger le clic. Sans réaction au bout de 10 s, elle passe à une sirène plus forte. Les simples distractions ne déclenchent qu'une notification. Le bouton *Tester l'alarme* des réglages permet de la voir.
- **Pause** : arrête la caméra pendant 15 min (durée réglable) et relance la surveillance toute seule.
- **Pause guidée 20-20-20** : proposée quand vous travaillez depuis longtemps ; 20 s à regarder au loin, avec compte à rebours.
- **Mini-fenêtre** : petite fenêtre toujours visible, déplaçable, avec votre score et votre état.
- **Mode discret** : la vidéo n'est jamais affichée, l'analyse continue normalement.
- **Qualité de l'image** : si un problème dure plus de quelques secondes, un bandeau l'explique avec un conseil concret. Les problèmes détectés sont une pièce trop sombre, le contre-jour, un visage surexposé, trop loin ou flou, et une caméra trop lente. Le bandeau disparaît dès que c'est corrigé. Fenêtre cachée, vous recevez une notification, une seule fois par problème. Le message est aussi transmis aux extensions. Voir [Images difficiles](#images-difficiles--pénombre-flou-contre-jour) pour la manière dont ces problèmes sont jugés.
- **Tendances** : l'historique montre vos journées les plus difficiles et les heures où la fatigue apparaît, pour placer vos pauses au bon moment. Survolez une colonne, ou parcourez-les avec les flèches du clavier, pour voir le détail.
- **Thème clair ou sombre** : par défaut, il suit le mode de Windows, y compris quand celui-ci change. Les deux palettes respectent un contraste d'au moins 4,5:1 (norme WCAG AA), et l'état est toujours écrit en toutes lettres, jamais signalé par la couleur seule.

Les réglages sont enregistrés automatiquement dans `~/.fatigue_guard/settings.json`.

### Démarrage automatique avec Windows

```powershell
fatigue-guard autostart on                    # surveillance active dès l'ouverture de session
fatigue-guard autostart on --profile etude    # avec un autre profil
fatigue-guard autostart on --no-monitoring    # en attente dans la zone de notification, caméra éteinte
fatigue-guard autostart status
fatigue-guard autostart off
```

L'application démarre sans fenêtre, dans la zone de notification. Le réglage est aussi accessible par un clic droit sur son icône (« Démarrer avec Windows »). Il ne concerne que votre compte utilisateur et ne demande pas de droits administrateur.

Si l'application tourne déjà, la relancer n'ouvre pas une seconde instance : elle affiche simplement la fenêtre existante.

### Test guidé

`fatigue-guard evaluate` vous fait prendre une quinzaine de poses (yeux fermés, tête en arrière, tête sur l'épaule, bâillement, hochement de tête, téléphone en main, bâillement derrière la main, main au menton, lunettes de soleil si vous en avez…), signalées par des bips pour celles où vos yeux sont fermés. Il affiche pour chacune si elle a été détectée, et enregistre les mesures chiffrées (aucune image) dans `~/.fatigue_guard/evaluations/`. Ce fichier sert à régler les seuils sur votre visage, votre caméra et votre éclairage.

Après un changement de réglage, `fatigue-guard evaluate --replay <fichier.csv>` repasse un enregistrement dans le code actuel, sans caméra, et réaffiche le tableau.

Quand la surveillance tourne, fermer la fenêtre la laisse active en arrière-plan ; l'icône de la zone de notification change de couleur selon votre état et permet de quitter.

## Extension VS Code

L'extension lit l'état de l'application et l'affiche dans la barre d'état (par exemple `87 % Attentif`). Elle peut démarrer et arrêter la surveillance, et relaie les alertes en notifications.

Téléchargez `fatigue-guard-<version>.vsix` depuis la [dernière version](https://github.com/Philippe-Coder/D-tection-de-Fatigue-par-Vision-par-Ordinateur/releases/latest), puis installez-le :

```powershell
code --install-extension fatigue-guard-<version>.vsix
```

Ou construisez-le depuis les sources :

```powershell
cd vscode-extension
npx @vscode/vsce package
```

Si l'application a été installée avec l'installateur Windows, l'extension la trouve toute seule. Sinon, indiquez dans les réglages de VS Code le chemin de la commande si elle n'est pas dans le `PATH` :

```json
"fatigueGuard.command": "C:\\chemin\\du\\projet\\.venv\\Scripts\\fatigue-guard.exe"
```

## Extension de navigateur

L'extension affiche le score de vigilance sur l'icône du navigateur, ouvre une fenêtre de suivi et relaie les alertes. Testée sur Chrome et Edge.

1. Ouvrez `chrome://extensions` (ou `edge://extensions`) et activez le **mode développeur**.
2. Cliquez sur **Charger l'extension non empaquetée** et choisissez le dossier [browser-extension/](browser-extension/).
3. Lancez l'application : `fatigue-guard gui --minimized`.

Détails dans [browser-extension/README.md](browser-extension/README.md).

### Serveur local

L'application expose son état sur `http://127.0.0.1:8765/status` (JSON, chiffres uniquement). Il n'est joignable que depuis votre machine. Les commandes (`/start`, `/stop`, `/show`, `/recalibrate`) exigent un en-tête qu'une page web ne peut pas envoyer, et seules les extensions de navigateur sont autorisées en accès croisé : un site web quelconque ne peut ni lire votre état ni piloter l'application.

---

## Entraînement du CNN des yeux (facultatif)

Sans entraînement, l'application fonctionne déjà avec MediaPipe. Le CNN ajoute un second avis sur l'état des yeux (ouvert / fermé), utile avec des lunettes ou en faible lumière.

```powershell
pip install -e ".[train]"
fatigue-guard train                 # télécharge le MRL Eye Dataset puis entraîne
fatigue-guard train --limit 8000    # essai rapide
```

Le script :

1. télécharge le **MRL Eye Dataset** (environ 85 000 images d'yeux, 37 personnes) ;
2. sépare entraînement, validation et test **par personne**, pour mesurer la généralisation à des visages jamais vus ;
3. entraîne un petit CNN (4 couches de convolution, entrée 32×32 en niveaux de gris) avec arrêt anticipé ;
4. exporte le modèle dans `models/eye_state.onnx` et vérifie qu'OpenCV reproduit les résultats ;
5. écrit le rapport de précision dans `models/eye_state_report.json`.

L'application détecte et utilise automatiquement le modèle au lancement suivant (`--no-cnn` pour comparer sans).

Le modèle fourni dans `models/` a été entraîné ainsi (12 époques, environ 15 minutes sur processeur). Sur les 7 190 images de test, issues de personnes absentes de l'entraînement : **94,0 % de précision**, 93,7 % des yeux fermés détectés, 96,8 % de fiabilité quand il annonce « fermé ». Les images du jeu de données sont en infrarouge : sur une webcam ordinaire, les performances peuvent différer.

---

## Architecture

```
fatigue_guard/
├── config.py      profils et constantes
├── detector.py    visage : 478 points, blendshapes, pose (MediaPipe Face Landmarker)
├── features.py    mesures géométriques (yeux, bouche, angles de la tête)
├── eye_cnn.py     CNN d'état des yeux, inférence ONNX via OpenCV
├── analyzer.py    analyse temporelle, score de vigilance, alertes
├── engine.py      boucle caméra dans un thread dédié
├── quality.py     qualité de l'image sans biais de teinte : bruit, contre-jour et flou relatifs,
│                  réduction de bruit, lunettes de soleil, distance, fluidité
├── objects.py     téléphone (Object Detector, EfficientDet-Lite0) et main devant la bouche (Hand Landmarker)
├── people.py      plusieurs personnes : détection par tuiles, suivi, analyse de chacune
├── diagnostics.py journal de diagnostic (chiffres de l'usage réel, rejouables)
├── alerts.py      sons d'alerte (volume, boucle d'alarme)
├── settings.py    réglages de l'utilisateur (JSON)
├── storage.py     historique SQLite, bilans par jour et par heure, retours et ressentis
├── learning/      apprentissage local par vos retours
│   ├── portrait.py  repères personnels par caméra, appris des moments calmes
│   ├── eyes.py      modèle des yeux personnel : collecte, régression sur le CNN, validation
│   ├── feedback.py  régression logistique et garde-fous, gain de fatigue (ressenti KSS)
│   └── tuning.py    ajustements par profil, résumé lisible
├── server.py      serveur d'état local pour les extensions
├── ui/            tableau de bord PySide6
│   ├── theme.py     palette, feuille de style, icônes Fluent
│   ├── widgets.py   jauge, interrupteur, tuiles, vidéo, fil d'alertes
│   ├── pages.py     Accueil, Détails, Historique, Réglages
│   ├── overlays.py  alarme plein écran, pause guidée, mini-fenêtre
│   ├── onboarding.py assistant de premier lancement, test caméra et éclairage
│   └── window.py    fenêtre principale, zone de notification, lancement
├── cli.py         ligne de commande
└── training.py    entraînement du CNN
packaging/         installateur Windows
├── build.ps1          construction complète en une commande
├── fatigue_guard.spec PyInstaller : deux exécutables, modèles inclus
├── installer.iss      Inno Setup : assistant, options, mise à jour, désinstallation
├── make_assets.py     icône et images de l'assistant, dessinées depuis le logo
├── launcher.py        point d'entrée des exécutables (journal sans console)
└── rthook_matplotlib.py remplace une dépendance de MediaPipe inutilisée (~50 Mo)
vscode-extension/  extension VS Code
browser-extension/ extension Chrome / Edge (Manifest V3)
tests/             tests du cœur d'analyse (sans caméra)
benchmarks/        banc de robustesse de l'image, par teinte de peau (photos publiques)
```

| Brique | Choix | Raison |
|---|---|---|
| Suivi du visage | MediaPipe Face Landmarker | 478 points, pose et expressions en temps réel sur simple processeur |
| Interface | PySide6 (Qt 6) | liaison officielle Qt, rendu net sur écrans haute densité |
| Inférence du CNN | ONNX + OpenCV DNN | aucune dépendance lourde à l'exécution |
| Entraînement | PyTorch | uniquement pour entraîner, pas nécessaire pour utiliser |
| Historique | SQLite | intégré à Python, un seul fichier local |
| Version autonome | PyInstaller (mode dossier) | démarrage rapide, pas d'extraction temporaire, moins de faux positifs antivirus que le mode fichier unique |
| Installateur | Inno Setup 7 (64 bits) | standard éprouvé, installation par utilisateur sans droits administrateur, thème clair/sombre de Windows |

## Construire l'installateur

Prérequis : l'environnement de développement (`.venv`) et [Inno Setup 7](https://jrsoftware.org/isinfo.php), installé normalement ou en version portable dans `.tools\InnoSetup`.

```powershell
pip install pyinstaller -c requirements/constraints.txt
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

Le script dessine l'icône et les images de l'assistant, construit `dist\FatigueGuard\` avec PyInstaller et vérifie cette version avec `selftest`, sans caméra. Il produit ensuite `dist\FatigueGuard-Setup-<version>.exe` et son empreinte `.sha256`. La version vient de `fatigue_guard/__init__.py`.

Le dossier installé contient deux exécutables qui partagent les mêmes bibliothèques :
- `FatigueGuard.exe`, l'application, sans console ; ses messages vont dans `~/.fatigue_guard/logs/app.log` ;
- `fatigue-guard.exe`, la ligne de commande.

### Publication automatique (GitHub Actions)

Les releases ne se construisent plus à la main. Pousser un tag suffit :

1. mettre la nouvelle version dans `fatigue_guard/__init__.py`, `pyproject.toml`, `vscode-extension/package.json` et `browser-extension/manifest.json` ;
2. écrire les nouveautés dans `packaging/release-notes/vX.Y.Z.md` ;
3. `git tag -a vX.Y.Z -m "Fatigue Guard X.Y.Z"` puis `git push origin vX.Y.Z`.

Le workflow [`release.yml`](.github/workflows/release.yml) fait alors tout, sur un Windows propre de GitHub :
- il vérifie que le tag et les quatre versions concordent et que les notes existent ;
- il refuse de continuer si la release existe déjà, car **une release publiée n'est jamais remplacée** ;
- il lance l'analyse statique et tous les tests ;
- il installe Inno Setup 7.1.1 depuis sa source officielle, après en avoir vérifié l'empreinte ;
- il construit l'installateur, lance son autotest, puis l'extension VS Code et le zip navigateur ;
- il publie la release avec ses quatre fichiers, les notes et l'empreinte de l'installateur.

**Répétition** : avant une vraie publication, onglet *Actions → Release → Run workflow*. Le workflow fait tout sauf publier, et les fichiers construits restent téléchargeables 7 jours dans les résultats du workflow.

Toutes les versions (Python, bibliothèques, outils) viennent de `requirements/constraints.txt`. Les actions GitHub sont fixées sur l'empreinte exacte de leur version.

## Tests

```powershell
pip install -e ".[dev]" -c requirements/constraints.txt
pytest
```

Les mêmes tests tournent automatiquement sur GitHub ([`tests.yml`](.github/workflows/tests.yml)) à chaque modification poussée sur `main` et à chaque pull request.

Les tests simulent des scénarios complets (clignements normaux, micro-sommeil, bâillements, parole, regard détourné, absence, hochements de tête, coup d'œil au clavier, téléphone en main, bâillement caché, main au menton, lunettes de soleil…) avec une horloge virtuelle. L'interface est aussi testée hors écran : alarme et acquittement, pause et reprise, réglages enregistrés, mode discret, mini-fenêtre, graphiques de l'historique et bandeau de qualité. La qualité d'image est testée sur des images synthétiques : sombre, contre-jour, floue, visage lointain.

## Dépannage

- **Caméra inaccessible** : fermez les autres applications qui l'utilisent et autorisez l'accès dans *Paramètres → Confidentialité → Caméra*. Essayez `--camera 1`. Au démarrage, Fatigue Guard attend jusqu'à 8 s que la caméra soit prête, par exemple à l'ouverture de session.
- **Caméra perdue en cours de session** : la surveillance ne s'arrête jamais en silence. Une caméra débranchée, prise par une autre application, qui envoie une image figée ou qui ne répond plus après une mise en veille déclenche :
  - une notification Windows, même fenêtre cachée ;
  - un son ;
  - un bandeau rouge sur l'accueil ;
  - l'état « Caméra perdue » dans VS Code et le navigateur.

  Fatigue Guard réessaie seul toutes les quelques secondes et reprend dès que l'image revient. Il recalibre si la coupure a duré plus d'une minute.
- **« Caméra masquée »** : l'image est noire. Le cache de protection de la caméra est probablement fermé.
- **`pip install` échoue** : vérifiez que vous utilisez un Python officiel (`py -0p`), pas celui de MSYS2 ou du Microsoft Store.
- **Fausses alertes** : cliquez sur *Recalibrer* en regardant l'écran normalement, et vérifiez que votre visage est bien éclairé.
- **Port occupé** : lancez avec `--port 8766` et reportez ce port dans le réglage `fatigueGuard.port` de VS Code.
- **La version installée ne démarre pas** : lancez `fatigue-guard selftest` dans un terminal et consultez `~/.fatigue_guard/logs/app.log`.

## Vie privée

Les images de la webcam sont analysées en mémoire puis jetées. Seuls des chiffres (durée de session, score, nombre d'alertes, vos retours sur les alertes avec les angles mesurés à ce moment, et vos repères personnels) sont conservés, dans `~/.fatigue_guard/history.db`. Seule exception, à votre demande : `fatigue-guard evaluate --collect-eyes` garde de petites images de vos yeux (32×32, niveaux de gris) dans `~/.fatigue_guard/personnel/`, effaçables à tout moment avec `fatigue-guard eyes delete`.

## Licence

Distribué sous **licence MIT** — voir [LICENSE](LICENSE).

Copyright (c) 2026 Philippe-Coder
