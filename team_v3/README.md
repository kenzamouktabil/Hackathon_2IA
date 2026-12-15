# Humectation foliaire : modèle de l'équipe (v2)

## Stratégie retenue et pourquoi

Toutes les familles de modèles ont été comparées sur la même validation : 5 folds **groupés par station**, puisque les stations de test sont inconnues. Le score est la MAE sur les stations de métropole, années 2019-2025. Les mêmes données nettoyées et les mêmes variables d'entrée sont utilisées partout.

| Famille | Modèle | MAE (h/j) | RMSE |
|---|---|---|---|
| Physique / littérature | Heures RH ≥ 90 % (NHRH) | 3,55 | – |
| | Écart au point de rosée ≤ 2 °C (DPD) | 3,71 | – |
| | Bilan d'eau Penman-Monteith (implémenté, calibré) | 3,44 | 5,57 |
| Bagging | ExtraTrees | 2,66 | 4,08 |
| | Random Forest (meilleur modèle d'Alsafadi et al. 2024) | 2,62 | 4,07 |
| Réseau de neurones | MLP (256-128) | 2,71 | 4,19 |
| Deux étapes (Alsafadi 2024) | Classification sec/mouillé puis régression (LightGBM) | 2,53 | 4,19 |
| Mélange d'experts | 3 experts, aiguillage par GMM sur le climat des stations | 2,51 | 4,19 |
| Boosting | LightGBM L1 + feature Penman-Monteith | 2,51 | 4,18 |
| Deep learning | **U-Net 1D** (segmentation heure par heure) | 2,56 | 4,18 |
| **Ensemble** | **moyenne boosting + U-Net** | **2,47** | **4,10** |
| | Stacking (méta-régression médiane sur tous les modèles) | 2,46 | 4,13 |

Constats :
1. Les modèles physiques de la littérature, NHRH, DPD et Penman-Monteith, sont nettement moins bons, ce qui correspond aux MAE de 2 à 4 h publiées. En revanche, la sortie du modèle Penman-Monteith améliore les modèles d'apprentissage quand on la leur donne en entrée.
2. Les modèles tabulaires (boosting, mélange d'experts, deux étapes, RF) font tous les mêmes erreurs, à ±0,02 h près. Les combiner ne gagne presque rien (2,51 → 2,50).
3. Le **U-Net 1D** travaille directement sur la série horaire. Il fait des erreurs différentes de celles des modèles tabulaires : la moyenne des deux donne le plus gros gain (2,51 → 2,47).
4. Les biais propres à chaque station ne sont pas le facteur limitant. Même en connaissant le biais exact de chaque station, on ne gagnerait que 0,02 h. L'erreur se joue jour par jour.

### Vérification sur la réplique locale du split (8 stations × 2023/2025)
| Version | MAE |
|---|---|
| v1 (boosting + stacking horaire + filtre des pannes) | 2,853 |
| v2 sans U-Net (+ Penman-Monteith) | 2,873 |
| v2 complète (+ U-Net) | 2,871 |

Avec seulement 8 stations, dont 3 ont des pannes de capteur dans la vérité terrain, ces écarts de ±0,02 h ne sont pas significatifs. La validation croisée (35 stations, 7 ans, environ 120 000 jours) reste la référence. Utilisez les soumissions Kaggle pour départager v1 et v2.

## Architecture finale (`model.py`)

```
hourly series ─┬─> features physiques (point de rosée, DPD à 2 m et 50 cm, heures RH≥x, pluie, refroidissement)
               ├─> [physics_pm]  simulation Penman-Monteith du bilan d'eau du capteur → heures mouillées
               ├─> [hourly_stack] LightGBM horaire P(mouillé) → somme journalière (hors-fold)
               └─> [unet_ensemble] U-Net 1D (fenêtre 72 h → 24 sorties horaires) → somme journalière
daily series ──> features journalières, veille/lendemain, [adaptive_rh], [regime_flag]

LightGBM L1 journalier (3 seeds) ──┐
                                   ├── moyenne 50/50 ──> dh
U-Net 1D ──────────────────────────┘
[fault_filter] : jours où le capteur est en panne retirés de l'entraînement (pour tous les modèles)
```

Chaque bloc est un booléen du constructeur, donc l'ablation se fait directement avec `run.py --params '{"unet_ensemble": false}'`.

## Contributions originales (brouillon pour le rapport)
1. **Filtrage automatique des pannes du capteur d'humectation** (`fault_filter`). Les résidus hors-fold d'un premier modèle servent de référence météo. On exclut de l'entraînement les fenêtres de 21 jours où la mesure s'écarte trop de la prédiction (ratio < 0,35 ou > 2,5), les séries de ≥ 7 jours à 0 h alors que la météo prévoit de l'humectation et les séries bloquées à 24 h. Environ 10 % des jours sont concernés (des capteurs morts pendant des mois). Gain mesuré sur le split local : 2,97 → 2,85 h.
2. **Ensemble hétérogène arbres + U-Net 1D temporel** (`unet_ensemble`). Le U-Net, adapté du TP de segmentation d'images, segmente la série horaire en heures mouillées ou sèches. Sa perte combine une BCE horaire et un terme L1 sur la somme journalière, qui correspond à la métrique. Il commet des erreurs différentes des modèles tabulaires.
3. **Feature physique Penman-Monteith** (`physics_pm`). Une simulation horaire du bilan d'eau du capteur (dépôt de rosée, évaporation, interception de la pluie), avec un rayonnement net estimé à partir de `rg` et de la nébulosité, donne un modèle physique utilisable aussi sur des stations inconnues. Calibrée sur les stations d'entraînement, elle sert d'entrée au boosting.

Autres blocs : `hourly_stack` (modèle horaire par boosting), `adaptive_rh` (saturation propre à chaque sonde) et `regime_flag` (rupture du réseau au printemps 2018).

## Lancer sur le conteneur T4 : guide pas à pas

### 0. Organisation des fichiers
```
~/hackathon/
├── hackathon-2-ia-2026/      # données Kaggle telles quelles (train/, test/, sample_submission.csv, code_kit/)
└── team/                     # ce dossier
```

### 1. Environnement (une seule fois)
```bash
cd ~/hackathon
python3 -m venv env && source env/bin/activate
pip install --upgrade pip
pip install torch                 # la wheel Linux par défaut inclut CUDA ; sinon voir pytorch.org
pip install lightgbm numpy pandas
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # doit afficher True, Tesla T4
pip freeze | grep -iE "^(torch|lightgbm|numpy|pandas)==" > team/requirements.txt          # versions exactes à rendre
```

### 2. Tout lancer d'un coup
```bash
bash team/run_t4.sh hackathon-2-ia-2026
```
Le script vérifie le GPU, fait un test rapide sur l'échantillon du kit, entraîne le modèle final, prédit le test et écrit `outputs/submission.csv`, à soumettre sur Kaggle.
Durée estimée : 30 à 50 min. Le U-Net tourne sur le GPU, LightGBM sur les cœurs CPU.

### 3. Configuration finale (= valeurs par défaut de `Model`)
Les organisateurs relancent `run.py` sans paramètres, donc **les valeurs par défaut sont la configuration finale**.

| Bloc | Paramètre | Valeur | Raison |
|---|---|---|---|
| LightGBM journalier | `n_seeds`, `daily_rounds`, `daily_lr` | 5, 1200, 0,03 | Plus de graines et un pas plus petit réduisent la variance. Perte L1 = MAE. |
| LightGBM horaire | `hourly_frac`, `hourly_rounds` | 0,5, 400 | 50 % des ~3 M heures, entropie croisée sur `h` |
| U-Net 1D | `unet_epochs`, `unet_seeds`, `unet_base` | 15, 3, 48 | La perte baissait encore après 6 époques sur CPU. 3 graines moyennées. |
| | `unet_bs`, `unet_lr`, `unet_lam` | 512, 2e-3, 0,05 | OneCycleLR, AdamW, précision mixte sur GPU. `lam` = poids du terme L1 journalier. |
| Ensemble | `unet_weight` | 0,5 | Moyenne 50/50, la meilleure en validation croisée |
| Nettoyage | `fault_filter` | True | Fenêtres de 21 j, ratio mesuré/prédit hors de [0,35 ; 2,5], séries de 0 h ou de 24 h |

Pour tester une variante : `python hackathon-2-ia-2026/code_kit/run.py --team team ... --params '{"unet_epochs": 20}'`.
Sur CPU (votre PC), utilisez `--params "$(cat team/config_fast.json)"`.

### 4. Prétraitement (fait automatiquement dans `fit` et `predict`)
1. Lecture des CSV, filtrage physique des données horaires brutes (T ∈ [-40, 50] °C, RH ∈ [1, 100] %, pluie ∈ [0, 100] mm, rayonnement ∈ [0, 450] J/cm²/h, vent ∈ [0, 80] km/h).
2. Remise sur une grille horaire complète par station (les heures manquantes deviennent NaN), avec la convention du jeu de données : l'heure 24 appartient au jour J.
3. Variables dérivées : point de rosée (Magnus), écart au point de rosée à 2 m et à 50 cm (`i5`), VPD, `i5 - t`, cumuls de pluie sur 1 à 24 h, heures depuis la dernière pluie, durée de la période humide en cours, valeurs des heures précédentes et suivantes, encodage cyclique de l'heure et du jour de l'année.
4. Agrégats journaliers : heures avec RH ≥ 80…98 %, heures avec écart au point de rosée ≤ 1…4 °C, humidité du matin, du midi et du soir, valeurs de la veille et du lendemain.
5. Simulation Penman-Monteith horaire → heures mouillées « physiques ».
6. Pour le U-Net : 37 canaux (15 variables + 15 masques de valeurs manquantes + altitude, latitude, heure, jour, indicateur de régime), normalisation apprise dans `fit`, fenêtre de 72 h.
7. Cible : jours en panne retirés (`fault_filter`). Indicateur de régime fixé à 1 au test (2024 et 2026 sont après 2018).

### 5. Comparer des configurations de manière fiable (optionnel)
```bash
# validation croisée par station sur le modèle complet : 5 folds de ~7 stations, années 2022/2023/2025
python team/cv_model.py --train hackathon-2-ia-2026/train --out cv_default.csv
python team/cv_model.py --train hackathon-2-ia-2026/train --params '{"unet_weight": 0.6}' --out cv_w06.csv
# rapide : 2 folds seulement
python team/cv_model.py --train hackathon-2-ia-2026/train --only-folds 0,1 --params "$(cat team/config_fast.json)"
```
Comptez environ 30 à 45 min par fold avec la configuration par défaut. Ne gardez un changement que s'il améliore la MAE sur plusieurs folds, pas sur un seul.

### 6. Ablation pour le rapport (jeudi, 6 soumissions)
Avec `cv_model.py` en local, ou sur Kaggle, en désactivant une contribution à la fois :
`{"fault_filter": false}`, `{"unet_ensemble": false}`, `{"physics_pm": false}`.

## Références
- Alsafadi et al. (2024), *Prediction of daily leaf wetness duration using multi-step machine learning*, Comput. Electron. Agric. 224 : approche multi-step, RF.
- Sentelhas et al. (2006), Penman-Monteith appliqué à la LWD ; Montone et al. (2016), comparaison CART / DPD / NHRH / P-M.
- Kim et al., portabilité spatiale des modèles empiriques de LWD.
- Ronneberger et al. (2015), U-Net ; Furusho-Percot et al. (2025), jeu de données AgroClim.
