"""Partie 6 : lance toutes les expériences dans l'ordre, puis les figures de comparaison.

    uv run python -m ift6758.models.run_part6                  # tout (reprend où ça s'est arrêté)
    uv run python -m ift6758.models.run_part6 --steps tune     # une seule étape
    uv run python -m ift6758.models.run_part6 --list           # voir le plan et ce qui est fait
    uv run python -m ift6758.models.run_part6 --force mlp      # refaire une étape déjà faite

Une étape est sautée si son résultat existe déjà dans runs/ (on peut donc arrêter avec Ctrl+C
et relancer). Toutes les expériences utilisent la MÊME validation (random_games, seed 42) :
leurs courbes peuvent donc être superposées sur les mêmes figures.

Les idées testées (l'énoncé en demande 3-4) :
  1. XGBoost sur toutes les caractéristiques, réglage d'hyperparamètres (validation croisée par match)
  2. Sélection de caractéristiques (corrélations, permutation, SHAP, méthode wrapper)
  3. Autres types de modèles : réseau de neurones (MLP) et régression logistique sur toutes les colonnes
  4. Calibration isotonique des probabilités
  5. Découpage plus réfléchi : retirer les 20 premiers matchs de chaque équipe de l'entraînement
"""

from __future__ import annotations

import argparse
import shutil
import sys

import pandas as pd

from ift6758.models import compare, feature_selection, train
from ift6758.models.train import RUNS_DIR

# Options communes : données de la partie 4, et groupe Wandb « part6 » pour retrouver les runs ensemble
DATA = ["--data", "feat_eng_2"]
COMMON = DATA + ["--group", "part6"]
# Fichiers produits par des étapes précédentes et réutilisés par les suivantes :
TUNED = str(RUNS_DIR / "xgb-all-tuned" / "best_params.json")       # meilleurs hyperparamètres (étape tune)
SELECTED = str(RUNS_DIR / "feature-selection" / "selected.json")   # caractéristiques retenues (étape select)

# Le plan : une ligne par expérience, dans l'ordre d'exécution.
# (étape, nom du run, module qui l'exécute, options passées à ce module)

# default: XGBoost, les 19 caractéristiques, réglages par défaut : le point de départ
# tune: la même chose, avec une recherche d'hyperparamètres, qui sauvegarde best_params.json
# select: sélection de caractéristiques avec les réglages optimisés, qui sauvegarde selected.json
# selected: XGBoost réglé, sur les caractéristiques sélectionnées seulement
# logreg: régression logistique
# mlp: réseau de neurones (MLP)
# calibrate: XGBoost réglé, avec calibration isotonique
# skipfirst: XGBoost réglé, sans les 20 premiers matchs de chaque équipe dans l'entraînement
PLAN = [
    ("default", "xgb-all-default", train,
     ["--model", "xgb", "--features", "all", "--tags", "part6", "xgboost", "baseline"]),
    ("tune", "xgb-all-tuned", train,
     ["--model", "xgb", "--features", "all", "--search", "ift6758/models/grids/xgb.json",
      "--n-iter", "20", "--search-games-frac", "0.5", "--tags", "part6", "xgboost", "tuned"]),
    ("select", "feature-selection", feature_selection,
     ["--features", "all", "--params", TUNED]),
    ("selected", "xgb-selected", train,
     ["--model", "xgb", "--features", SELECTED, "--params", TUNED, "--tags", "part6", "xgboost", "feature-selection"]),
    ("logreg", "logreg-all", train,
     ["--model", "logreg", "--features", "all", "--tags", "part6", "logreg"]),
    ("mlp", "mlp-all", train,
     ["--model", "mlp", "--features", "all", "--tags", "part6", "mlp"]),
    ("calibrate", "xgb-tuned-isotonic", train,
     ["--model", "xgb", "--features", "all", "--params", TUNED, "--calibrate", "isotonic",
      "--tags", "part6", "xgboost", "calibration"]),
    ("skipfirst", "xgb-tuned-skipfirst", train,
     ["--model", "xgb", "--features", "all", "--params", TUNED, "--split", "skip_first_games",
      "--tags", "part6", "xgboost", "split"]),
]

# Figures du blogue : quelques modèles intéressants (l'énoncé en demande 3-4 par figure),
# avec la légende affichée pour chacun
BLOG_RUNS = {"xgb-all-tuned": "XGBoost réglé (toutes)", "xgb-selected": "XGBoost réglé (sélection)",
             "mlp-all": "MLP (toutes)", "xgb-tuned-isotonic": "XGBoost réglé + isotonique"}


# done : une étape est « complète » si son fichier de résultat existe dans runs/<nom>/
# le script ne refait pas les étapes déjà faites (sauf avec --force)
def done(name: str) -> bool:
    marker = "selected.json" if name == "feature-selection" else "val_predictions.parquet"
    return (RUNS_DIR / name / marker).exists()


# run_step : lance une étape, sauf si elle est déjà faite. Avec --force, on efface d'abord ses
# anciens fichiers. On appelle directement module.main(options) : comme si on avait tapé la
# commande « uv run python -m ift6758.models.train ... » avec ces options.
def run_step(step, name, module, extra, force):
    if done(name) and not force:
        print(f"[{step}] {name} : déjà fait, on saute (--force {step} pour refaire)")
        return
    if force and (RUNS_DIR / name).exists():
        shutil.rmtree(RUNS_DIR / name)  # --force: delete l'ancien run pour le refaire
    print(f"\n{'=' * 80}\n[{step}] {name}\n{'=' * 80}", flush=True)
    base = DATA if module is feature_selection else COMMON
    module.main(base + ["--name", name] + extra)


# summary : relit les prédictions de validation de chaque entraînement terminé et on trie par log loss,
# on veut donc des probabilités bien calibrées.
# Sauvegardé dans runs/part6_summary.csv : ce sont les chiffres du blogue.
def summary():
    """Tableau des métriques de validation de tous les runs faits (pour choisir le meilleur)."""
    from ift6758.models.evaluation import compute_metrics

    rows = {}
    for _, name, module, _ in PLAN:
        if module is train and done(name):
            preds = pd.read_parquet(RUNS_DIR / name / "val_predictions.parquet")
            rows[name] = compute_metrics(preds["y"], preds["p"])
    table = pd.DataFrame(rows).T.sort_values("log_loss")
    print("\nValidation (trié par log loss : plus bas = meilleures probabilités) :")
    print(table[["auc", "log_loss", "brier", "mean_pred", "goal_rate"]].round(4).to_string())
    table.to_csv(RUNS_DIR / "part6_summary.csv")
    return table


# main : lit les options (--steps, --force, --list), lance les étapes demandées dans l'ordre du
# plan, puis (étape compare) fait le tableau final, les 4 figures du blogue dans figures/part6/,
# et affiche la commande pour enregistrer le meilleur modèle dans le registre.
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = [s for s, *_ in PLAN]  # noms des étapes : default, tune, select...
    p.add_argument("--steps", nargs="*", default=steps + ["compare"], choices=steps + ["compare"])
    p.add_argument("--force", nargs="*", default=[], choices=steps)
    p.add_argument("--list", action="store_true")
    args = p.parse_args(argv)

    if args.list:
        for step, name, *_ in PLAN:
            print(f"{'[fait]' if done(name) else '[    ]'} {step:10s} {name}")
        return

    for step, name, module, extra in PLAN:
        if step in args.steps:
            # les étapes qui réutilisent les hyperparamètres réglés ont besoin de l'étape tune
            if "--params" in extra and not (RUNS_DIR / "xgb-all-tuned" / "best_params.json").exists():
                sys.exit(f"[{step}] a besoin des hyperparamètres réglés : lancez d'abord --steps tune")
            run_step(step, name, module, extra, step in args.force)

    if "compare" in args.steps:
        table = summary()
        runs = [r for r in BLOG_RUNS if done(r)]  # seulement les modèles déjà entraînés
        if len(runs) >= 2:
            compare.main(runs + ["--labels", *[BLOG_RUNS[r] for r in runs],
                                 "--out", "figures/part6", "--name", "part6-comparison"])
        print(f"\nMeilleur selon la log loss : {table.index[0]}  ->  enregistrez-le avec :")
        print(f"  uv run python -m ift6758.models.register {table.index[0]} --collection part6-best --aliases part6 best")


# Exécuté seulement quand on lance le fichier directement (pas lors d'un import)
if __name__ == "__main__":
    main()
