"""Entraîne un modèle, l'évalue sur la validation et enregistre tout dans Wandb.

Exemples (depuis data_science_project/) :

    # référence rapide
    uv run python -m ift6758.models.train --model logreg --features distance angle

    # XGBoost + recherche d'hyperparamètres (validation croisée groupée par match)
    uv run python -m ift6758.models.train --model xgb --search ift6758/models/grids/xgb.json --n-iter 20

    # idées pour la partie 6
    uv run python -m ift6758.models.train --model mlp
    uv run python -m ift6758.models.train --model xgb --split skip_first_games
    uv run python -m ift6758.models.train --model xgb --calibrate isotonic
    uv run python -m ift6758.models.train --model xgb --register part6-best --tags part6 final

    # avec les caractéristiques de la partie 4 (ce qu'utilise run_part6.py)
    uv run python -m ift6758.models.train --model xgb --data feat_eng_2 --features all

Chaque exécution :
  * crée un run Wandb (config = modèle, hyperparamètres, caractéristiques, découpage, empreinte des données) ;
  * enregistre les métriques de validation (AUC, log loss, Brier...) et les 4 figures ;
  * sauvegarde le modèle (.joblib) et les prédictions de validation dans runs/<nom>/ ;
  * envoie le modèle comme artefact Wandb, et le lie au registre si --register est donné.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import wandb  # importer wandb avant sklearn (recommandé par l'énoncé)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from ift6758.models.data import (DEFAULT_FEATURES, TARGET, dataset_hash, load_dataset,
                                 resolve_features, split_feature_types)
from ift6758.models.estimators import MODELS, build_model
from ift6758.models.evaluation import add_random_baseline, compute_metrics, make_all_figures
from ift6758.models.split import STRATEGIES, split_train_val
from ift6758.models.tracking import log_figures, log_model, start_run

# Dossier où chaque run sauvegarde ses fichiers : runs/<nom du run>/ (ignoré par git)
RUNS_DIR = Path("runs")


# parse_args : lit les options de la ligne de commande (--model, --features, --search...).
# argv=None -> lit la vraie ligne de commande ; run_part6.py passe plutôt une liste d'options
# directement, pour lancer plusieurs expériences depuis Python.
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--features", nargs="+", default=DEFAULT_FEATURES,
                   help="colonnes, un ensemble nommé (part2, part4, all) ou un fichier .json")
    p.add_argument("--data", default=None, help="Parquet/CSV (défaut : dataframe de la partie 2)")
    p.add_argument("--split", choices=STRATEGIES, default="random_games")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--skip-first-n", type=int, default=20)
    p.add_argument("--params", default="{}",
                   help='hyperparamètres en JSON (ex. \'{"max_depth": 4}\') ou fichier .json '
                        '(ex. runs/xgb-tuned/best_params.json)')
    p.add_argument("--calibrate", choices=["sigmoid", "isotonic"], default=None)
    p.add_argument("--search", default=None, help="fichier JSON {hyperparamètre: [valeurs]} pour RandomizedSearchCV")
    p.add_argument("--n-iter", type=int, default=20)
    p.add_argument("--search-games-frac", type=float, default=1.0,
                   help="fraction des matchs d'entraînement utilisée pour la recherche (accélère) ; "
                        "le meilleur modèle est ensuite réentraîné sur tout l'entraînement")
    p.add_argument("--cv", type=int, default=3)
    p.add_argument("--scoring", default="roc_auc", help="métrique de la recherche (roc_auc, neg_log_loss...)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default=None, help="nom du run (défaut : généré)")
    p.add_argument("--tags", nargs="*", default=["part6"])
    p.add_argument("--group", default=None, help="groupe Wandb, ex. part6")
    p.add_argument("--register", default=None, metavar="COLLECTION",
                   help="lier le modèle au registre Wandb sous ce nom (ex. part6-best)")
    return p.parse_args(argv)


# run_search : cherche les meilleurs hyperparamètres. On essaie n_iter combinaisons tirées au hasard
# dans la grille (ex. grids/xgb.json) et on garde celle qui a le meilleur score moyen en validation
# croisée (cv plis). Retourne les meilleurs hyperparamètres et le tableau de tous les essais.
def run_search(model, grid: dict, X, y, groups, args):
    """Recherche aléatoire avec validation croisée groupée par match, sur l'entraînement seulement.

    La validation (val) n'est JAMAIS utilisée ici : elle reste réservée à la comparaison finale.
    GroupKFold : les tirs d'un même match restent dans le même pli.
    """
    # Dans un Pipeline, un hyperparamètre se nomme <étape>__<nom> : « clf__max_depth » vise
    # le classifieur. Avec la calibration, le pipeline est lui-même dans « estimator ».
    prefix = "estimator__clf__" if args.calibrate else "clf__"
    dist = {f"{prefix}{k}": v for k, v in grid.items()}
    search = RandomizedSearchCV(model, dist, n_iter=args.n_iter, scoring=args.scoring,
                                cv=GroupKFold(n_splits=args.cv), random_state=args.seed,
                                n_jobs=1, refit=True, verbose=1)
    search.fit(X, y, groups=groups)  # groups=game_id : utilisé par GroupKFold
    # Tableau des essais : une ligne par combinaison, ses valeurs et son score moyen / écart-type
    results = pd.DataFrame(search.cv_results_)
    keep = [c for c in results.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
    results = results[keep].sort_values("rank_test_score")
    results.columns = [c.replace("param_", "").replace(prefix, "") for c in results.columns]
    # .item() : np.int64(400) -> 400, pour que best_params.json se relise correctement
    best = {k.replace(prefix, ""): (v.item() if hasattr(v, "item") else v)
            for k, v in search.best_params_.items()}
    return best, results


# plot_search : une petite figure par hyperparamètre. Chaque point = un essai de la recherche ;
# la ligne noire relie le meilleur score obtenu pour chaque valeur. Permet de voir quelles
# valeurs aident (et lesquelles ne changent rien), pour justifier le choix dans le blogue.
def plot_search(results: pd.DataFrame, grid: dict, scoring: str):
    """Une petite figure par hyperparamètre : score de validation croisée selon sa valeur.

    Sert à justifier le choix des hyperparamètres dans le blogue (demandé à la partie 5).
    """
    names = list(grid)
    ncols = 3
    nrows = -(-len(names) // ncols)  # division arrondie vers le haut
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        x = results[name].astype(str)
        order = sorted(x.unique(), key=lambda v: (len(v), v))  # ordre lisible des valeurs
        means = results.groupby(x)["mean_test_score"]
        ax.scatter([order.index(v) for v in x], results["mean_test_score"], alpha=0.6, s=18)
        ax.plot(range(len(order)), [means.max()[v] for v in order], color="black", lw=1, label="meilleur")
        ax.set_xticks(range(len(order)), order, rotation=30, fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.set_ylabel(f"CV {scoring}", fontsize=8)
    for ax in list(axes.flat)[len(names):]:  # cases vides de la grille de figures
        ax.axis("off")
    fig.suptitle("Recherche d'hyperparamètres (validation croisée groupée par match)")
    fig.tight_layout()
    return fig


# main : UNE expérience complète, dans l'ordre :
#   1. données : chargement, découpage par match, séparation numérique / texte ;
#   2. run Wandb avec toute la configuration (pour la reproductibilité) ;
#   3. entraînement (avec ou sans recherche d'hyperparamètres) ;
#   4. évaluation sur la validation : métriques + les 4 figures ;
#   5. sauvegarde dans runs/<nom>/ et dans Wandb (modèle, prédictions de validation).
def main(argv=None):
    args = parse_args(argv)
    args.features = resolve_features(args.features)
    # --params accepte du JSON ou un fichier (ex. les meilleurs hyperparamètres d'un run précédent)
    params = json.loads(Path(args.params).read_text() if args.params.endswith(".json") else args.params)

    # --- données -----------------------------------------------------------------------
    df = load_dataset(args.data)
    train, val = split_train_val(df, args.split, args.val_frac, args.seed, args.skip_first_n)
    numeric, categorical = split_feature_types(df, args.features)
    X_train, y_train = train[args.features], train[TARGET].astype(int)
    X_val, y_val = val[args.features], val[TARGET].astype(int)

    # Nom du run : celui donné par --name, sinon généré (ex. xgb-random_games-19f-isotonic)
    name = args.name or f"{args.model}-{args.split}-{len(args.features)}f" + (f"-{args.calibrate}" if args.calibrate else "")
    # Tout ce qu'il faut pour savoir comment le modèle a été créé (visible dans Wandb)
    config = {
        "model": args.model, "params": params, "features": args.features,
        "numeric_features": numeric, "categorical_features": categorical,
        "split": args.split, "val_frac": args.val_frac, "seed": args.seed,
        "skip_first_n": args.skip_first_n if args.split == "skip_first_games" else None,
        "calibrate": args.calibrate, "data": args.data or "feat_eng_1 (partie 2)",
        "data_hash": dataset_hash(df[args.features + [TARGET, "game_id"]]),
        "n_train": len(train), "n_val": len(val),
        "seasons": sorted(df["season"].astype(int).unique().tolist()),
    }
    run = start_run(name, config, tags=args.tags, group=args.group)
    out_dir = RUNS_DIR / run.name  # dossier local des fichiers de ce run
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- entraînement ------------------------------------------------------------------
    model = build_model(args.model, numeric, categorical, params, args.calibrate, args.seed)
    t0 = time.perf_counter()
    if args.search:
        grid = json.loads(Path(args.search).read_text())
        # Recherche sur une partie des matchs (plus rapide), puis réentraînement sur TOUT
        search_set = train
        if args.search_games_frac < 1.0:
            games = train["game_id"].drop_duplicates().sample(frac=args.search_games_frac, random_state=args.seed)
            search_set = train[train["game_id"].isin(games)]
        best, results = run_search(model, grid, search_set[args.features], search_set[TARGET].astype(int),
                                   search_set["game_id"], args)
        # Nouveau modèle avec les meilleurs hyperparamètres, entraîné sur TOUT l'entraînement
        model = build_model(args.model, numeric, categorical, {**params, **best}, args.calibrate, args.seed)
        model.fit(X_train, y_train)

        # Résultats de la recherche : dans Wandb, en CSV, et best_params.json (réutilisable avec --params)
        run.config.update({"best_params": best, "search_grid": grid, "search_scoring": args.scoring,
                           "search_rows": len(search_set)}, allow_val_change=True)
        run.log({"search/results": wandb.Table(dataframe=results.astype(str))})
        results.to_csv(out_dir / "search_results.csv", index=False)
        (out_dir / "best_params.json").write_text(json.dumps({**params, **best}, indent=2, default=str))
        fig = plot_search(results, grid, args.scoring)
        fig.savefig(out_dir / "search.png", dpi=150)
        run.log({"search/plot": wandb.Image(fig)})
        plt.close(fig)
        print("Meilleurs hyperparamètres :", best)
    else:
        model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    # --- évaluation sur la validation --------------------------------------------------
    # predict_proba donne [P(pas but), P(but)] pour chaque tir : on garde la 2e colonne
    p_val = model.predict_proba(X_val)[:, 1]
    metrics = {f"val/{k}": v for k, v in compute_metrics(y_val, p_val).items()}
    metrics["fit_seconds"] = fit_seconds
    run.summary.update(metrics)
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=2))

    # Les 4 figures avec ce modèle + la référence aléatoire ; envoyées dans Wandb et en PNG
    figures = make_all_figures(add_random_baseline({name: (y_val, p_val)}, y_val))
    log_figures(run, figures)
    for key, fig in figures.items():
        fig.savefig(out_dir / f"{key}.png", dpi=150)
        plt.close(fig)

    # prédictions de validation : servent à superposer plusieurs modèles (compare.py)
    preds = val[["game_id", "event_id"]].assign(y=y_val.to_numpy(), p=p_val) if "event_id" in val else \
        pd.DataFrame({"y": y_val.to_numpy(), "p": p_val})
    preds.to_parquet(out_dir / "val_predictions.parquet", index=False)

    # --- sauvegarde du modèle ----------------------------------------------------------
    # joblib : sauvegarde le pipeline complet (préparation + classifieur) dans un seul fichier
    model_path = out_dir / "model.joblib"
    joblib.dump(model, model_path)
    (out_dir / "config.json").write_text(json.dumps({**config, **dict(run.config)}, indent=2, default=str))

    # Le modèle va dans CE run Wandb ; il n'est lié au registre que si --register est donné
    # (impossible hors ligne). register.py permet aussi de le faire plus tard.
    if run.settings._offline and args.register:
        print("Mode hors ligne : le modèle est sauvegardé mais pas lié au registre.")
    log_model(run, model_path, artifact_name=f"model-{run.name}",
              metadata={**config, **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}},
              register_as=None if run.settings._offline else args.register,
              aliases=["latest"] + ([args.register] if args.register else []))

    # Les prédictions de validation aussi, pour pouvoir refaire les figures sans réentraîner
    preds_art = wandb.Artifact(f"val-preds-{run.name}", type="predictions")
    preds_art.add_file(str(out_dir / "val_predictions.parquet"))
    run.log_artifact(preds_art)

    print(f"Fichiers : {out_dir.resolve()}")
    print(f"Run Wandb : {run.url or '(hors ligne)'}")
    run.finish()  # termine le run et finit l'envoi vers Wandb


# Exécuté seulement quand on lance le fichier (uv run python -m ift6758.models.train ...),
# pas quand un autre fichier fait « from ift6758.models import train »
if __name__ == "__main__":
    main()
