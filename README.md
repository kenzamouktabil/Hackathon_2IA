# Hackathon 2026 — durée d'humectation foliaire

## Arborescence
```
code_kit/          kit du prof (NE PAS MODIFIER : run.py est le script officiel)
team/              ce qu'on rend : model.py (classe Model), requirements.txt, modules annexes
scripts/
  make_split.py    crée un split de validation local au format du prof (+ truth.csv)
  cv.sh            validation croisée 5 folds (stations jamais vues, années 2023 et 2025)
  to_submission.py convertit predictions.csv -> format Kaggle (id,dh)
data/              (ignoré par git) train/, test/, sample_submission.csv
results/           (ignoré par git) prédictions, soumissions
EXPERIMENTS.md     journal des essais : qui, quoi, score CV, score Kaggle
```

## Installation (une fois par personne, dans le conteneur)
```bash
git clone <URL_DU_REPO> hackathon && cd hackathon
python -m venv env && source env/bin/activate
pip install -r team/requirements.txt
# données : copier le zip Kaggle dans data/ puis
cd data && unzip hackathon-2-ia-2026.zip && cd ..
```

## Commandes
```bash
# test rapide (quelques secondes) sur le mini-jeu du prof
python code_kit/run.py --team team --train code_kit/sample/train --test code_kit/sample/test

# validation croisée locale = LE score de référence
bash scripts/cv.sh
bash scripts/cv.sh '{"calendar_features": false}'   # ablation d'une contribution

# prédiction finale + fichier Kaggle
python code_kit/run.py --team team --train data/train --test data/test --out results/pred_full.csv
python scripts/to_submission.py --pred results/pred_full.csv --sample data/sample_submission.csv --out results/submission.csv
```

## Règles d'équipe
- Une branche par idée (`feat/hourly-features`, `feat/era5`...), merge dans `main` seulement si le score CV baisse.
- Chaque contribution = un paramètre booléen du constructeur de `Model`, `True` par défaut.
- Chaque essai -> une ligne dans EXPERIMENTS.md.
- Calculs longs : dans `tmux` pour ne pas les perdre si la connexion coupe.
