"""Sélection de caractéristiques (partie 6) : quelles colonnes le modèle utilise vraiment ?

Trois approches, toutes calculées sur l'ENTRAÎNEMENT seulement (la validation reste intacte
pour la comparaison finale) :
  1. Corrélations entre caractéristiques (Spearman)  -> repérer les colonnes redondantes ;
  2. Importance par permutation (baisse d'AUC quand on mélange une colonne) + valeurs SHAP ;
  3. Méthode « wrapper » : on garde les k plus importantes (k = 3, 5, 7...) et on mesure l'AUC.
     On choisit le plus petit k dont l'AUC est à moins de --tolerance de la meilleure.

Pour mesurer sans toucher à la validation, on sépare l'entraînement en deux par MATCH :
80 % pour entraîner, 20 % (« hold-out interne ») pour évaluer.

Utilisation (depuis data_science_project/) :
    uv run python -m ift6758.models.feature_selection --data feat_eng_2 --features all \\
        --params runs/xgb-all-tuned/best_params.json

Sorties dans runs/<nom>/ : figures PNG, importances.csv, subsets.csv et selected.json
(à réutiliser avec  train --features runs/<nom>/selected.json).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import wandb  # importer wandb avant sklearn (recommandé par l'énoncé)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, roc_auc_score

from ift6758.models.data import TARGET, load_dataset, resolve_features, split_feature_types
from ift6758.models.estimators import build_model
from ift6758.models.split import split_train_val
from ift6758.models.tracking import log_figures, start_run
from ift6758.models.train import RUNS_DIR


# parse_args : options de la ligne de commande. Les valeurs par défaut correspondent à ce que
# run_part6.py utilise (données de la partie 4, toutes les caractéristiques).
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="feat_eng_2")
    p.add_argument("--features", nargs="+", default=["all"])
    p.add_argument("--params", default="{}", help="hyperparamètres XGBoost (JSON ou fichier .json)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.2, help="même valeur que train.py (pour exclure la même validation)")
    p.add_argument("--tolerance", type=float, default=0.002, help="perte d'AUC acceptée pour un modèle plus simple")
    p.add_argument("--n-repeats", type=int, default=3, help="répétitions de l'importance par permutation")
    p.add_argument("--shap-rows", type=int, default=5000, help="0 pour sauter SHAP")
    p.add_argument("--name", default="feature-selection")
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
# plot_correlation : carte des corrélations entre caractéristiques numériques (rouge = varient
# ensemble, bleu = en sens inverse). Deux colonnes très corrélées portent la même information :
# on peut probablement en retirer une. Seules les valeurs fortes (|r| >= 0,5) sont écrites.
def plot_correlation(X: pd.DataFrame, numeric: list[str]):
    """Matrice de corrélation de Spearman (rangs : robuste aux valeurs extrêmes)."""
    corr = X[numeric].astype("Float64").astype(float).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(0.55 * len(numeric) + 3, 0.5 * len(numeric) + 2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric)), numeric, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(numeric)), numeric, fontsize=8)
    for i in range(len(numeric)):
        for j in range(len(numeric)):
            if i != j and abs(corr.iat[i, j]) >= 0.5:  # on n'écrit que les fortes corrélations
                ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="corrélation de Spearman")
    ax.set_title("Corrélations entre caractéristiques (entraînement)")
    fig.tight_layout()
    return fig, corr


# plot_importance : barres d'importance, une par caractéristique.
#   gauche : importance par permutation (baisse d'AUC quand on mélange la colonne, ± écart-type) ;
#   droite : SHAP (contribution moyenne de la colonne aux prédictions), si disponible.
# Deux méthodes différentes qui s'accordent = un classement plus fiable.
def plot_importance(imp: pd.DataFrame):
    """Importance par permutation (barres + écart-type) et SHAP si disponible."""
    has_shap = "shap_mean_abs" in imp
    fig, axes = plt.subplots(1, 2 if has_shap else 1, figsize=(11 if has_shap else 6, 0.32 * len(imp) + 1.5),
                             squeeze=False)
    order = imp.sort_values("perm_auc_drop")
    axes[0, 0].barh(order.index, order["perm_auc_drop"], xerr=order["perm_auc_std"], color="tab:blue")
    axes[0, 0].set(xlabel="Baisse d'AUC quand la colonne est mélangée", title="Importance par permutation")
    if has_shap:
        o2 = imp.sort_values("shap_mean_abs")
        axes[0, 1].barh(o2.index, o2["shap_mean_abs"], color="tab:orange")
        axes[0, 1].set(xlabel="Moyenne de |valeur SHAP| (log-odds)", title="SHAP")
    for ax in axes.flat:
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


# plot_subsets : résultat de la méthode « wrapper ». AUC (bleu) et log loss (rouge) quand on ne
# garde que les k caractéristiques les plus importantes. La ligne pointillée verticale montre
# le k choisi : le plus petit dont l'AUC est au-dessus de « meilleure AUC − tolérance ».
def plot_subsets(subsets: pd.DataFrame, chosen_k: int, tolerance: float):
    """AUC (et log loss) du hold-out interne selon le nombre de caractéristiques gardées."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(subsets["k"], subsets["auc"], marker="o", label="AUC")
    best = subsets["auc"].max()
    ax.axhline(best - tolerance, ls="--", color="gray", label=f"meilleure AUC − {tolerance}")
    ax.axvline(chosen_k, ls=":", color="black", label=f"choix : k = {chosen_k}")
    ax.set(xlabel="Nombre de caractéristiques gardées (les plus importantes)", ylabel="AUC (hold-out interne)",
           title="Sélection « wrapper » des caractéristiques")
    ax2 = ax.twinx()  # deuxième axe vertical (à droite) pour la log loss
    ax2.plot(subsets["k"], subsets["log_loss"], marker="s", color="tab:red", alpha=0.6, label="log loss")
    ax2.set_ylabel("log loss", color="tab:red")
    # une seule légende pour les deux axes, au milieu à droite (zone vide entre les deux courbes)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------------------
# shap_importance : importance SHAP de chaque caractéristique. Pour chaque tir, SHAP dit de
# combien chaque colonne a poussé la prédiction vers « but » ou « pas but » ; on fait la moyenne
# des valeurs absolues. Le modèle voit des colonnes encodées (ex. shot_type_wrist, shot_type_slap,
# indicateurs de valeurs manquantes) : on les regroupe par caractéristique d'origine pour
# obtenir un score par colonne du dataframe.
def shap_importance(model, X: pd.DataFrame, features: list[str], seed: int, n_rows: int = 5000) -> pd.Series:
    """Moyenne de |valeur SHAP| par caractéristique d'origine.

    On utilise le calcul SHAP intégré à XGBoost (pred_contribs=True) plutôt que le paquet `shap` :
    certaines versions de `shap` ne savent pas lire les modèles XGBoost 3.x. Les valeurs sont
    les mêmes (algorithme TreeSHAP), en unités de log-odds.
    """
    import xgboost as xgb

    prep = model[:-1]   # dtypes + ColumnTransformer
    clf = model[-1]     # XGBClassifier
    sample = X.sample(min(len(X), n_rows), random_state=seed)  # échantillon : SHAP est coûteux
    Z = prep.transform(sample)                    # données telles que le classifieur les voit
    Z = Z.toarray() if hasattr(Z, "toarray") else Z  # matrice creuse -> tableau normal
    # une colonne par caractéristique encodée + une dernière colonne pour le biais (on la retire)
    values = clf.get_booster().predict(xgb.DMatrix(np.asarray(Z, dtype=float)), pred_contribs=True)[:, :-1]
    out_names = prep[-1].get_feature_names_out()  # noms des colonnes encodées

    # original : retrouve la caractéristique d'origine d'une colonne encodée
    def original(name: str) -> str:
        # "cat__shot_type_wrist" -> "shot_type" ; "num__missingindicator_x" -> "x"
        name = name.split("__", 1)[1].replace("missingindicator_", "")
        return next(f for f in sorted(features, key=len, reverse=True) if name == f or name.startswith(f + "_"))

    # moyenne de |SHAP| par colonne encodée, puis somme par caractéristique d'origine
    per_col = pd.Series(np.abs(values).mean(axis=0), index=[original(n) for n in out_names])
    return per_col.groupby(level=0).sum().reindex(features).fillna(0.0)


# main : la sélection complète, en 3 étapes (corrélations, importances, wrapper), puis
# sauvegarde dans runs/<nom>/ et dans Wandb. Tout se fait sur l'ENTRAÎNEMENT : on le recoupe
# en « entraînement interne » (80 % des matchs) et « hold-out interne » (20 %) pour mesurer,
# sans jamais toucher à la validation qui sert à comparer les modèles à la fin.
def main(argv=None):
    args = parse_args(argv)
    features = resolve_features(args.features)
    params = json.loads(Path(args.params).read_text() if args.params.endswith(".json") else args.params)

    # Mêmes données et même validation que train.py ; on ne garde que l'entraînement
    df = load_dataset(args.data)
    train, _ = split_train_val(df, "random_games", args.val_frac, args.seed)
    # hold-out interne : 20 % des MATCHS d'entraînement
    inner_train, inner_hold = split_train_val(train, "random_games", 0.2, args.seed + 1)
    numeric, categorical = split_feature_types(df, features)
    y_tr, y_ho = inner_train[TARGET].astype(int), inner_hold[TARGET].astype(int)

    run = start_run(args.name, {"features": features, "params": params, "tolerance": args.tolerance,
                                "n_inner_train": len(inner_train), "n_inner_holdout": len(inner_hold)},
                    job_type="feature-selection", tags=["part6", "feature-selection"])
    out = RUNS_DIR / run.name
    out.mkdir(parents=True, exist_ok=True)
    figures = {}

    # 1. Corrélations
    figures["correlation"], corr = plot_correlation(inner_train, numeric)
    corr.to_csv(out / "correlation.csv")
    # paires très corrélées : on garde le triangle supérieur pour ne pas compter chaque paire 2 fois
    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
             .loc[lambda s: s.abs() >= 0.8].sort_values(key=abs, ascending=False))
    print("Paires très corrélées (|r| >= 0.8) :\n", pairs.round(3).to_string() if len(pairs) else "aucune")

    # 2. Modèle complet + importances
    t0 = time.perf_counter()
    model = build_model("xgb", numeric, categorical, params, seed=args.seed).fit(inner_train[features], y_tr)
    print(f"Modèle complet entraîné en {time.perf_counter() - t0:.0f} s")
    # Permutation : pour chaque colonne, on mélange ses valeurs dans le hold-out (n_repeats fois)
    # et on mesure la baisse d'AUC. Grosse baisse = le modèle dépend beaucoup de cette colonne.
    perm = permutation_importance(model, inner_hold[features], y_ho, scoring="roc_auc",
                                  n_repeats=args.n_repeats, random_state=args.seed, n_jobs=1)
    imp = pd.DataFrame({"perm_auc_drop": perm.importances_mean, "perm_auc_std": perm.importances_std},
                       index=features)
    if args.shap_rows:
        try:
            imp["shap_mean_abs"] = shap_importance(model, inner_hold[features], features, args.seed, args.shap_rows)
        except Exception as e:  # SHAP est un complément : un problème ne doit pas arrêter la sélection
            print(f"SHAP sauté ({type(e).__name__}: {e})")
    imp = imp.sort_values("perm_auc_drop", ascending=False)
    imp.to_csv(out / "importances.csv")
    figures["importance"] = plot_importance(imp)
    print(imp.round(4).to_string())

    # 3. Wrapper : top-k selon l'importance par permutation
    ranking = list(imp.index)  # caractéristiques de la plus à la moins importante
    # tailles testées : 1, 2, 3, puis 5, 7, 9... jusqu'à toutes
    ks = sorted(set([1, 2, 3] + list(range(5, len(ranking), 2)) + [len(ranking)]))
    rows = []
    for k in ks:
        cols = ranking[:k]  # les k plus importantes ; un nouveau modèle est entraîné sur celles-là
        num_k, cat_k = split_feature_types(df, cols)
        m = build_model("xgb", num_k, cat_k, params, seed=args.seed).fit(inner_train[cols], y_tr)
        p = m.predict_proba(inner_hold[cols])[:, 1]
        rows.append({"k": k, "auc": roc_auc_score(y_ho, p), "log_loss": log_loss(y_ho, p), "features": cols})
        print(f"k={k:2d}  AUC={rows[-1]['auc']:.4f}  log loss={rows[-1]['log_loss']:.4f}", flush=True)
    subsets = pd.DataFrame(rows)
    best_auc = subsets["auc"].max()
    chosen = subsets[subsets["auc"] >= best_auc - args.tolerance].iloc[0]  # le plus petit k acceptable
    figures["subsets"] = plot_subsets(subsets, int(chosen["k"]), args.tolerance)
    subsets.drop(columns="features").to_csv(out / "subsets.csv", index=False)

    # selected.json : réutilisable avec  train --features runs/<nom>/selected.json
    selected = {"features": chosen["features"], "k": int(chosen["k"]), "auc_inner": float(chosen["auc"]),
                "best_auc_inner": float(best_auc), "tolerance": args.tolerance,
                "dropped": [f for f in features if f not in chosen["features"]]}
    (out / "selected.json").write_text(json.dumps(selected, indent=2))
    print(f"\nSélection : {selected['k']} caractéristiques -> {selected['features']}")
    print(f"Retirées : {selected['dropped']}")

    # Wandb + fichiers
    for key, fig in figures.items():
        fig.savefig(out / f"{key}.png", dpi=150)
    log_figures(run, figures, prefix="feature_selection")
    run.log({"feature_selection/importances": wandb.Table(dataframe=imp.reset_index(names="feature")),
             "feature_selection/subsets": wandb.Table(dataframe=subsets.drop(columns="features"))})
    run.summary.update({"selected_k": selected["k"], "selected_features": selected["features"]})
    art = wandb.Artifact(f"selected-features-{run.name}", type="feature-set")
    art.add_file(str(out / "selected.json"))
    run.log_artifact(art)
    run.finish()
    for fig in figures.values():
        plt.close(fig)
    print(f"Fichiers : {out.resolve()}")


# Exécuté seulement quand on lance le fichier directement (pas lors d'un import)
if __name__ == "__main__":
    main()
