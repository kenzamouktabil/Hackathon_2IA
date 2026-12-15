# team_pinnEM : PINN seul + traitement EM des pannes de capteur (sans LightGBM)

- `model.py` : classe `Model` (interface du kit). Booléens : `fault_filter`, `fault_em`, `regime_flag`.
- `pinn_physics.py` : le PINN du coéquipier, avec trois ajouts : poids EM dans la BCE (`w`), entrée `post` (régime 2018) et exécution sur GPU.
- `pinn_frame.py` : construction des entrées du PINN (identique à l'original), plus filtrage des valeurs horaires aberrantes, grille horaire complète et indicateur `post`.
- `make_submission.py` : conversion au format Kaggle.

Étapes de `fit` :
1. 5 PINN hors-fold (groupes de stations) → prédiction « météo » de chaque station → résidus journaliers.
2. Règles évidentes (≥ 7 j à 0 h, bloqué à 24 h) retirées, puis EM sur N(μ, σ²) + U(−24, 24) → poids τ par jour.
3. `n_seeds` PINN finaux sur toutes les stations, avec la BCE pondérée par τ. Prédiction : moyenne des PINN, puis somme des 24 h.

La ligne de log `out-of-fold MAE x.xxx h` donne directement une estimation de la MAE du PINN seul sur des stations inconnues (étape 1 : 8 époques, sans EM).

Paramètres : `epochs=12`, `oof_epochs=8`, `n_seeds=2`, `n_folds=5`, `lr=3e-3`.
