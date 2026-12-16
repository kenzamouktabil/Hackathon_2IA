# Modèle de durée d'humectation foliaire (LightGBM + PINN)

Ce dossier contient tout le code nécessaire pour **entraîner** le modèle et **prédire** la durée d'humectation foliaire journalière (`dh`, en heures, de 0 à 24) à partir des données météo des stations INRAE du hackathon.

> **Version corrigée (`team_pinn_lightgbm`) :**
> - `regime_flag=True` (défaut) : variable `post` (0 avant avril 2018, 1 après, toujours 1 au test) ajoutée au PINN, au LightGBM horaire, au modèle journalier et à la recalibration. Elle corrige la sous-estimation due au changement de capteurs de 2018 (la version précédente prédisait en moyenne 0,66 h de moins).
> - `fault_em=True` (défaut) : traitement EM des pannes de capteur.
> - `pinn_epochs=24` (défaut), comme le recommande le cahier de bord.
> - Le PINN tourne sur GPU s'il est disponible.
> Avec `{"fault_em": false, "regime_flag": false, "pinn_epochs": 12}`, les prédictions sont identiques au code d'origine (vérifié sur CPU).

> **Ajout (option `fault_em`, désactivée par défaut) :** traitement probabiliste des pannes du capteur d'humectation.
> Un LightGBM journalier hors-fold (par groupes de stations) donne une référence. Les pannes évidentes sont retirées : ≥ 7 jours à 0 h alors que la météo prévoit de l'humectation, ou capteur bloqué à 24 h.
> Ensuite, un algorithme EM sur le mélange N(μ, σ²) + U(−24, 24) des résidus journaliers donne à chaque jour un poids τ, la probabilité que le capteur soit fiable.
> Ce poids est appliqué au PINN (BCE), au LightGBM horaire, à la recalibration journalière et au modèle journalier de repli.
> Avec `fault_em=false`, le code et les prédictions sont **identiques** à la version d'origine (vérifié).

---

## 1. Contenu du dossier

| Fichier | Rôle |
|---|---|
| `model.py` | Le modèle complet : classe `Model` avec `fit(train_dir)` et `predict(test_dir)` |
| `pinn_physics.py` | Le PINN (réseau récurrent informé par la physique), utilisé par `model.py` |
| `requirements.txt` | Versions exactes des bibliothèques |
| `train_predict.py` | Script pour entraîner, sauvegarder, recharger et prédire, sans le kit du hackathon |
| `README.md` | Ce document |

Les **données ne sont pas incluses** : il faut les fichiers du hackathon (dossiers `train/` et `test/`).

---

## 2. Ce que fait le modèle

```
météo horaire ──► variables physiques (point de rosée, Penman-Monteith, rayonnement, réservoirs d'eau…)
              ──► PINN : estime ce que la station ne mesure pas
                  (température de la feuille, nébulosité la nuit, eau sur la feuille, flux de chaleur)
              ──► LightGBM horaire : probabilité que la feuille soit mouillée, heure par heure
              ──► somme sur la journée ──► correction journalière ──► dh (heures)
```

- **Le PINN sert d'extracteur de variables physiques.** C'est un GRU bidirectionnel dont les sorties alimentent des équations physiques : bilan d'énergie de la feuille (contrainte dans la perte), film d'eau et sorption (calculés exactement heure par heure). Il est entraîné de zéro sur les données fournies, sans poids pré-entraînés.
- **Pas de fuite d'information.** Les stations d'entraînement sont réparties en 5 groupes ; on entraîne un PINN par groupe laissé de côté, et les variables physiques d'une station viennent toujours d'un PINN qui ne l'a jamais vue. Au test, les 5 PINN sont appliqués et les prédictions moyennées.
- **Repli.** Les jours sans données horaires utilisables (moins de 12 heures) sont prédits par un LightGBM journalier.

> La « feuille » est en réalité le **capteur d'humectation** (Cimel HU 1871, à 50 cm) : le modèle prédit ce que mesure ce capteur.

---

## 3. Installation

Python 3.12 ou 3.13 recommandé.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

**Sans GPU :** `torch` installé depuis PyPI télécharge environ 3 Go de bibliothèques CUDA inutiles. Pour une installation légère sur processeur :

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.5.3 pandas==3.0.5 lightgbm==4.7.0
```

Le code tourne entièrement sur processeur (il n'utilise pas le GPU).

---

## 4. Données attendues

Chaque dossier (`train/`, `test/`) doit avoir cette structure :

```
train/
├── daily/<station_id>.csv     une ligne par jour  (station_id, date_j, tm, tn, tx, um, …, dh)
├── hourly/<station_id>.csv    une ligne par heure (station_id, date_j, heure, t, u, u8, u9, rr, rg, par_h, vx, vt, i5, h)
└── stations.csv               station_id, altitude, longitude, latitude, …
```

- `h` (horaire) et `dh` (journalier) sont les cibles : présentes dans `train/`, vides dans `test/`.
- `heure` va de 1 à 24, en **UTC** ; `rr`, `rg`, `vt` et `h` portent sur l'heure précédente.
- `station_id` doit être lu comme du texte (les identifiants commencent parfois par 0).

---

## 5. Utilisation

### 5.1 Avec le script fourni (`train_predict.py`)

```bash
# entraîner puis prédire
python train_predict.py --train chemin/train --test chemin/test --out predictions.csv

# entraîner une fois et sauvegarder le modèle
python train_predict.py --train chemin/train --test chemin/test --out predictions.csv --save modele.pkl

# réutiliser le modèle sauvegardé, sans réentraîner
python train_predict.py --load modele.pkl --test chemin/test --out predictions.csv

# mesurer l'erreur si on a la vérité (CSV : station_id, date, dh)
python train_predict.py --train chemin/train --test chemin/test --out p.csv --truth verite.csv
```

Le fichier de sortie contient trois colonnes : `station_id`, `date`, `dh`.

> Le fichier `.pkl` contient du code Python sérialisé : ne chargez que des modèles dont vous connaissez la provenance.

### 5.2 Avec le script officiel du hackathon (`run.py` du kit)

```bash
python code_kit/run.py --team chemin/vers/ce_dossier --train train --test test --out pred.csv
```

### 5.3 Depuis Python

```python
from model import Model

m = Model()                      # options par défaut (version retenue)
m.fit("chemin/train")
pred = m.predict("chemin/test")  # DataFrame : station_id, date, dh
```

---

## 6. Options du modèle

Toutes les options se passent à `Model(...)`, ou en JSON via `--params '{"nom": valeur}'`.

| Option | Défaut | Rôle |
|---|---|---|
| `physics_features` | `True` | Variables physiques horaires (point de rosée, rayonnement, Penman-Monteith, réservoirs d'eau) |
| `context_features` | `True` | Décalages, moyennes glissantes, cumuls de pluie, heures depuis la dernière pluie |
| `hourly_model` | `True` | Modèle horaire ; si `False`, seul le LightGBM journalier est utilisé |
| `recalibration` | `True` | Correction journalière (perte L1) de la somme des probabilités horaires |
| `pinn_features` | `True` | États physiques du PINN ajoutés au LightGBM horaire |
| `clean_labels` | `False` | Retire les labels jugés erronés (capteur en panne) ; désactivé car sans gain mesuré |
| `pinn_epochs` | `12` | Nombre d'époques d'entraînement de chaque PINN |
| `n_folds` | `5` | Nombre de groupes de stations (donc de PINN et de modèles horaires) |
| `hourly_sample` | `0.35` | Part des heures utilisées pour entraîner le LightGBM horaire |
| `hourly_trees` | `400` | Nombre d'arbres du LightGBM horaire |
| `seed` | `0` | Graine du hasard (reproductibilité) |

Exemple — modèle sans PINN (plus rapide, sans `torch`) : `--params '{"pinn_features": false}'`.

---

## 7. Durée et mémoire

Mesuré sur une machine à 2 cœurs, sans GPU :

| Étape | 31 stations | 39 stations (estimation) |
|---|---|---|
| Entraînement complet | ~45 min (dont ~35 min pour les 5 PINN) | ~1 h |
| Entraînement sans PINN | ~7 min | ~9 min |
| Prédiction | ~2 min | ~2 min |
| Mémoire au pic | ~4,3 Go | ~5,5 Go |

---

## 8. Performances mesurées

Validation : 8 stations retirées complètement de l'entraînement (années 2022, 2023, 2025), entraînement sur les 31 autres. Erreur absolue moyenne journalière :

| Modèle | MAE (h) |
|---|---|
| Médiane constante | 5,70 (autre validation) |
| LightGBM journalier seul | 3,04 |
| PINN seul | 2,70 |
| LightGBM horaire sans PINN | 2,536 |
| **Modèle complet (ce dossier)** | **2,496** |

L'erreur varie beaucoup d'une station à l'autre (de 1,5 h à 4,3 h). La principale source d'erreur restante est le comportement propre au capteur de chaque station (vieillissement, sensibilité), que la météo ne permet pas de prédire.

---

## 9. Reproductibilité

- Toutes les graines sont fixées (`seed=0` ; le PINN du groupe *k* utilise la graine *k*).
- Deux exécutions sur la même machine donnent les mêmes résultats. Entre machines différentes, de petits écarts numériques sont possibles (bibliothèques de calcul, nombre de cœurs).

---

## 10. Dépannage

| Problème | Solution |
|---|---|
| `ModuleNotFoundError: pinn_physics` | Lancer le script depuis ce dossier, ou garder `model.py` et `pinn_physics.py` ensemble |
| Mémoire insuffisante | Réduire `hourly_sample` (ex. 0,2) ; ou `pinn_features=false` |
| Entraînement trop long | `pinn_features=false` (−0,04 h de précision environ) |
| Identifiants de station tronqués | Lire les CSV avec `dtype={"station_id": str}` |
| Installation de `torch` très lourde | Utiliser l'index CPU (section 3) |

---

## 11. Limites connues

- Validation sur un seul découpage de 8 stations : les écarts de quelques centièmes d'heure entre variantes ne sont pas significatifs.
- Le PINN lit aussi les heures suivantes (GRU bidirectionnel) : le modèle **reconstitue** une journée dont la météo est connue, il ne **prévoit** pas.
- Les stations d'outre-mer semblent enregistrées en heure locale et non en UTC ; ce décalage n'est pas corrigé.
- L'installation dans un environnement vierge et l'entraînement sur les 39 stations n'ont pas encore été testés de bout en bout.
