"""Superpose plusieurs modèles sur les 4 figures.

Lit les prédictions de validation sauvegardées par train.py dans runs:


    uv run python -m ift6758.models.compare xgb-random_games-3f mlp-random_games-3f \
        --labels "XGBoost" "MLP" --out figures/part6 --name part6-comparison

Les PNG sont écrits dans --out (à copier dans le blogue) et envoyés dans un run Wandb.
Les modèles doivent avoir été évalués sur la MÊME validation (même --split et --seed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import wandb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ift6758.models.evaluation import add_random_baseline, compute_metrics, make_all_figures
from ift6758.models.tracking import log_figures, start_run
from ift6758.models.train import RUNS_DIR


# main : lit les prédictions de validation de chaque run demandé, vérifie qu'ils ont tous la
# même validation, puis trace les 4 figures avec une courbe par modèle (+ la référence aléatoire).
# Écrit les PNG et un tableau de métriques dans --out, et les envoie dans un run Wandb.
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="noms des dossiers dans runs/")
    p.add_argument("--labels", nargs="*", default=None, help="légendes (même ordre que runs)")
    p.add_argument("--out", default="figures/comparison")
    p.add_argument("--name", default="comparison")
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args(argv)

    labels = args.labels or args.runs  # sans --labels, la légende est le nom du run
    if len(labels) != len(args.runs):
        raise ValueError("--labels doit avoir autant d'éléments que de runs")

    curves, ref_y = {}, None
    for run_name, label in zip(args.runs, labels):
        preds = pd.read_parquet(RUNS_DIR / run_name / "val_predictions.parquet")
        y = preds["y"].to_numpy()
        # safeguard : comparer des modèles évalués sur des tirs différents n'aurait pas de sens
        # si la validation est différente on ne peut pas comparer
        if ref_y is not None and (len(y) != len(ref_y) or not np.array_equal(y, ref_y)):
            raise ValueError(f"{run_name} n'a pas la même validation que les autres (vérifiez --split / --seed).")
        ref_y = y
        curves[label] = (y, preds["p"].to_numpy())

    # une ligne par modèle, les colonnes contient les métriques AUC, log loss, Brier...
    table = pd.DataFrame({label: compute_metrics(y, p) for label, (y, p) in curves.items()}).T
    print(table.round(4))

    # dessine les 4 figures pour le blog
    figures = make_all_figures(add_random_baseline(curves, ref_y))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for key, fig in figures.items():
        fig.savefig(out / f"{key}.png", dpi=150)
    table.to_csv(out / "metrics.csv")
    print(f"Figures : {out.resolve()}")

    # envoie les figures et le tableau dans un run Wandb
    if not args.no_wandb:  # --no-wandb : seulement les fichiers locaux
        run = start_run(args.name, {"runs": args.runs, "labels": labels}, job_type="compare", tags=["comparison"])
        log_figures(run, figures)
        run.log({"metrics": wandb.Table(dataframe=table.reset_index(names="model"))})
        run.finish()
    for fig in figures.values():
        plt.close(fig)  # libère la mémoire des figures


# Exécuté seulement quand on lance le fichier directement (pas lors d'un import)
if __name__ == "__main__":
    main()
