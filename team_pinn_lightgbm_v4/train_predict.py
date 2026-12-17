"""Entraîner et/ou utiliser le modèle d'humectation foliaire sans le script run.py du kit.

Exemples
--------
# entraîner sur train/, prédire test/, écrire les prédictions
python train_predict.py --train chemin/train --test chemin/test --out predictions.csv

# idem, en sauvegardant le modèle entraîné pour le réutiliser plus tard
python train_predict.py --train chemin/train --test chemin/test --out predictions.csv --save modele.pkl

# prédire seulement, avec un modèle déjà entraîné (pas de nouvel entraînement)
python train_predict.py --load modele.pkl --test chemin/test --out predictions.csv

# calculer la MAE si on a la vérité (colonnes station_id, date, dh)
python train_predict.py --train chemin/train --test chemin/test --out predictions.csv --truth verite.csv

# changer des options du modèle (mêmes noms que les paramètres de Model)
python train_predict.py --train chemin/train --test chemin/test --out p.csv --params '{"pinn_features": false}'
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # pour importer model.py et pinn_physics.py
from model import Model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", help="dossier d'entraînement (daily/, hourly/, stations.csv)")
    ap.add_argument("--test", help="dossier à prédire (même structure)")
    ap.add_argument("--out", help="fichier CSV de sortie (station_id, date, dh)")
    ap.add_argument("--params", default="{}", help="options du modèle au format JSON")
    ap.add_argument("--save", help="sauvegarder le modèle entraîné (pickle)")
    ap.add_argument("--load", help="charger un modèle déjà entraîné au lieu d'entraîner")
    ap.add_argument("--truth", help="CSV de vérité (station_id, date, dh) pour calculer la MAE")
    a = ap.parse_args()

    if a.load:
        with open(a.load, "rb") as f:
            model = pickle.load(f)
        print(f"Modèle chargé depuis {a.load}")
    else:
        if not a.train:
            ap.error("--train est obligatoire si --load n'est pas donné")
        model = Model(**json.loads(a.params))
        t0 = time.time()
        model.fit(a.train)
        print(f"Entraînement : {time.time() - t0:.0f} s", flush=True)
        if a.save:
            with open(a.save, "wb") as f:
                pickle.dump(model, f)
            print(f"Modèle sauvegardé dans {a.save}")

    if a.test:
        if not a.out:
            ap.error("--out est obligatoire avec --test")
        t0 = time.time()
        pred = model.predict(a.test)
        pred["dh"] = pred["dh"].clip(0, 24)
        pred.to_csv(a.out, index=False)
        print(f"Prédiction : {time.time() - t0:.0f} s ; {len(pred)} lignes écrites dans {a.out}")
        if a.truth:
            tru = pd.read_csv(a.truth, dtype={"station_id": str}).dropna(subset=["dh"])
            m = tru.merge(pred, on=["station_id", "date"], suffixes=("", "_pred"))
            print(f"MAE sur {len(m)} jours : {np.abs(m.dh - m.dh_pred).mean():.3f} h")


if __name__ == "__main__":
    main()
