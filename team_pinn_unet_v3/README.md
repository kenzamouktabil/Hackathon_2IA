# team_pinn_unet_v3 : PINN + U-Net qui reçoit les grandeurs physiques du PINN (sans LightGBM)

Basé sur `team_pinnEM_v2` (Kaggle 2,448). Une seule nouveauté : `unet_pinn_states`.

## Pipeline (`fit`)
1. Grille horaire propre, indicateur 2018 (`regime_flag`), variables physiques.
2. **5 PINN hors-fold** (24 époques), par groupes de stations. Chacun calcule, pour les stations qu'il n'a pas vues, 11 grandeurs horaires : probabilité mouillé, écart T° feuille − air, écart au point de rosée de la feuille, humidité à la feuille, nébulosité, film d'eau, eau de sorption, évaporation réelle et potentielle, rayonnement net, flux de chaleur. Pas de fuite.
3. **Filtre EM** (`fault_em`) à partir des résidus de ces PINN hors-fold.
4. **2 PINN finaux** (24 époques, perte journalière, poids EM) : branche « physicien ».
5. **3 U-Net** dont l'entrée contient la météo (15 variables) **+ les 11 grandeurs du PINN** (`unet_pinn_states`), avec les masques et les variables statiques.
6. Prédiction : PINN finaux d'un côté ; U-Net prédit avec les grandeurs de chacun des 5 PINN hors-fold, puis moyenne ; moyenne 50/50 des deux branches.

## Booléens (ablation)
`fault_filter`, `fault_em`, `regime_flag`, `daily_l1`, `unet_ensemble`, `unet_pinn_states`.
`{"unet_pinn_states": false}` = U-Net sur la météo seule (principe de la v2).

## Durée estimée (T4) : ~2 h (5 PINN hors-fold ~65 min, 2 PINN finaux ~30 min, U-Net, prédiction).
