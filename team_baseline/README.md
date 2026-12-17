# team_baseline : modèle de référence naïf (pour le rapport, pas le modèle rendu)

3 U-Net 1D sur les **mesures brutes** seulement : pas de physique (ni PINN, ni variable physique calculée, ni données
externes) et **aucun traitement des pannes** du capteur (tous les jours étiquetés comptent pareil).
Prédiction = moyenne des 3 U-Net. Environ 5 minutes sur GPU.

```
python code_kit/run.py --team team_baseline --train data/train --test data/test --out results/preds_baseline.csv
python team_baseline/make_submission.py results/preds_baseline.csv data/sample_submission.csv results/submission_baseline.csv
```
