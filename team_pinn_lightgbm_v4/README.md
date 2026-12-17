# team_pinn_lightgbm_v4 : PINN v4 (gel) -> LightGBM horaire

Base : `team_pinn_lightgbm` (validation 2,523, Kaggle 2,528). Seul changement : le PINN qui fournit les grandeurs
physiques au LightGBM est **exactement celui de `team_pinnEM_v4`** (Kaggle 2,434 avec U-Net) :
grille horaire complète (`pinn_frame.py`), perte L1 sur les journées entières, poids EM, indicateur 2018,
**gel** dans la physique du capteur + distance à la mer et dépôt lessivé en entrées (`sensor_physics`).

## Pipeline
1. Nettoyage EM des pannes du capteur (modèle journalier de référence hors groupe), indicateur 2018.
2. 5 PINN v4 hors groupe (24 passages) -> 15 grandeurs horaires par ligne (11 + glace, fraction gelée, ...),
   rattachées aux lignes horaires par station / jour / heure. Chaque station reçoit les grandeurs d'un PINN
   qui ne l'a jamais vue.
3. LightGBM horaire (entropie croisée) sur météo + variables physiques + grandeurs du PINN, somme sur la journée,
   recalibrage journalier L1 ; modèle journalier de secours.
4. Test : LightGBM appliqué avec les grandeurs de chacun des 5 PINN, moyenne.

## Booléens (ablation)
`physics_features`, `context_features`, `hourly_model`, `recalibration`, `pinn_features`, `fault_em`,
`regime_flag`, `sensor_physics` (`false` = PINN v4 sans gel ni entrées marines).

## Données externes
`sensor_physics` lit `ne_10m_coastline.geojson` (voir `external_data.md`) : lancer avec `--external external`.
