# team_final_gel_mlp_unet : PINN avec gel -> MLP, en moyenne 50/50 avec un U-Net (sans LightGBM)

Fusion de `team_pinnEM_v4` (PINN avec physique du capteur, Kaggle 2,434 avec U-Net) et de `team_pinn_mlp_unet`
(MLP sur les grandeurs physiques du PINN). Le fichier `pinn_physics.py` est celui de la v4, inchangé.

## Pipeline (`fit`)
1. Grille horaire propre, indicateur 2018 (`regime_flag`), variables physiques.
2. **5 PINN hors groupe** (24 passages) avec **gel** (`sensor_physics`) : chaque station d'entraînement reçoit les
   15 grandeurs physiques horaires d'un PINN qui ne l'a jamais vue (dont glace et fraction gelée).
3. **Filtre EM** (`fault_em`) à partir des résidus de ces PINN.
4. **Branche physique** (`pinn_mlp`) : grandeurs résumées par jour + météo du jour -> **MLP** (L1 pondérée EM,
   3 graines). En test : MLP appliqué aux grandeurs de chacun des 5 PINN, puis moyenne.
5. **3 U-Net** sur la météo horaire.
6. Prédiction = **50 % branche physique + 50 % U-Net**.

## Booléens (ablation)
`fault_filter`, `fault_em`, `regime_flag`, `daily_l1`, `unet_ensemble`, `pinn_mlp`, `sensor_physics`.
- `{"sensor_physics": false}` : sans gel (= version 5).
- `{"pinn_mlp": false, "oof_epochs": 8, "n_seeds": 3}` : sans MLP (= v4 de l'équipe, PINN finaux + U-Net).

## Données externes
`sensor_physics` lit `ne_10m_coastline.geojson` (voir `external_data.md`) : lancer avec `--external external`.

## Validation
`cv_model.py` enregistre les deux branches (colonnes `physics`, `unet`) ; `python cv_weights.py <csv>` donne la
MAE pour plusieurs poids de la moyenne sans réentraîner.
