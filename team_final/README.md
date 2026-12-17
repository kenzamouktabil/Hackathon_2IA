# Durée d'humectation foliaire : PINN de la feuille et du capteur + U-Net (sans gradient boosting)

## Contributions originales (booléens du constructeur `Model`, activées par défaut)
| Booléen | Contribution | Désactivée (`false`) |
|---|---|---|
| `physics_informed` | **L'introduction de la physique dans le modèle** : un PINN dans l'ensemble (équations du bilan d'énergie, du film d'eau et de la sorption, résidu d'énergie dans la perte), la physique du capteur (gel ; distance à la mer et dépôt, données externes), et les variables physiques calculées en entrée du PINN et du U-Net | Modèle purement « données » : U-Net seul sur les mesures brutes, sans PINN ni GRU ; la référence de l'EM vient de 5 U-Net hors groupe |
| `fault_em` | Pannes du capteur : chaque jour d'entraînement pondéré par sa probabilité d'être fiable (EM sur le mélange N(mu, sigma²) + U(-24, 24) des résidus hors groupe) | Contrôle qualité par seuils fixes |

Option d'analyse (pas une contribution) : `pinn_mode="gru"` garde l'ensemble mais remplace le PINN par un GRU sur
les mesures brutes, sans physique, avec le U-Net complet. Elle isole l'effet des équations dans le réseau.

## Parties fixes (toujours actives)
Indicateur de la rupture des capteurs au printemps 2018 (découverte dans les données) ; filtrage des plages physiques
et grille horaire complète ; perte L1 sur la somme journalière ; moyenne 50/50 PINN / U-Net.

## Données externes (obligatoires)
Trait de côte Natural Earth, voir `external_data.md` (URL et version). Lancer avec `--external <dossier>`.

## Lancer
```
python code_kit/run.py --team team_final --train data/train --test data/test --external external --out preds.csv
python team_final/make_submission.py preds.csv data/sample_submission.csv submission.csv
```
Ablation : ajouter `--params '{"physics_informed": false}'` ou `--params '{"fault_em": false}'`.
Durée : environ 1 h 15 sur un GPU Tesla T4 (budget : 6 h). Sur CPU, beaucoup plus long.

## Validation interne
`python team_final/cv_model.py --train data/train --external external --only-folds 0,1 --out cv.csv`
(stations groupées, années 2022, 2023 et 2025 cachées).
