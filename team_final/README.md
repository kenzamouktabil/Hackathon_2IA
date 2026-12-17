# Durée d'humectation foliaire : PINN de la feuille et du capteur + U-Net (sans gradient boosting)

## Architecture de base
PINN (GRU bidirectionnel + bilan d'énergie de la feuille, film d'eau, sorption), moyenné à 50/50 avec un U-Net 1D
(fenêtre de 72 h).

## Contributions originales (booléens du constructeur `Model`, activées par défaut)
| Booléen | Contribution | Désactivée (`false`) |
|---|---|---|
| `physics_informed` | **Toute la physique de la branche PINN** : équations dans le réseau (bilan d'énergie avec résidu dans la perte, film d'eau, sorption, a priori nuageux) ; physique du capteur (gel : phase glace, point de givre, chaleur de fusion, perte de signal sur la glace) avec distance à la mer et dépôt lessivé (données externes) ; variables physiques dérivées en entrée (écarts au point de rosée, déficit de saturation, rayonnement net, Penman-Monteith, hauteur du soleil, indice de ciel clair) | GRU classique sur les mesures brutes seulement, sans équation, sans terme physique dans la perte, sans données externes. Le U-Net est inchangé |
| `fault_em` | Pannes du capteur : chaque jour d'entraînement pondéré par sa probabilité d'être fiable (EM sur le mélange N(mu, sigma²) + U(-24, 24) des résidus hors groupe) | Contrôle qualité par seuils fixes |

## Parties fixes (toujours actives, pas des contributions)
Indicateur de la rupture des capteurs au printemps 2018 (découverte dans les données) ; filtrage des plages physiques
et grille horaire complète ; perte L1 sur la somme journalière ; moyenne 50/50 avec le U-Net.

## Données externes
Trait de côte Natural Earth, voir `external_data.md`. Lancer avec `--external <dossier>` (inutile si `physics_informed=false`).

## Lancer
```
python code_kit/run.py --team team_final --train data/train --test data/test --external external --out preds.csv
python team_final/make_submission.py preds.csv data/sample_submission.csv submission.csv
```
Ablation : `--params '{"physics_informed": false}'` ou `--params '{"fault_em": false}'`.
Durée : environ 1 h 15 sur un GPU Tesla T4 (budget : 6 h).
