"""Partie 7 : évaluation finale des modèles enregistrés sur l'ensemble de test 2023-24.

Pour chaque ensemble de test (saison régulière, puis séries éliminatoires) :
  1. charge les tirs 2023-24 avec les caractéristiques de la partie 4 (feat_eng_2) ;
  2. récupère chaque modèle dans Wandb (registre, sinon artefact du projet) ;
  3. donne à chaque modèle ses propres colonnes (celles vues à l'entraînement) et prédit ;
  4. trace les 4 figures (une courbe par modèle) et un tableau de métriques ;
  5. enregistre les PNG dans --out et envoie tout dans un run Wandb.

Utilisation (depuis data_science_project/) :
    $env:WANDB_ENTITY = "IFT6758-2026-A06"
    uv run python -m ift6758.models.eval_test

Rappel : l'ensemble de test ne sert qu'à l'évaluation finale. On ne modifie plus les modèles
après avoir vu ces résultats.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import wandb  # importer wandb avant sklearn (recommandé par l'énoncé)

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
import torch

from ift6758.data.nhl import PLAYOFFS, REGULAR
from ift6758.features.feat_eng_2 import load_feat_eng_2_df
from ift6758.models.data import TARGET, to_model_dtypes
from ift6758.models.evaluation import add_random_baseline, compute_metrics, make_all_figures
from ift6758.models.tracking import DEFAULT_PROJECT, log_figures, start_run

TEST_SEASON = 2023

# Modèles à évaluer : (légende, chemin dans le registre, artefact de secours dans le projet).
# Le secours sert si le modèle n'est pas (encore) lié au registre.
MODELS = [
    ("Régression logistique (distance)", "wandb-registry-model/part3-logreg:reg_log_dist", "reg_log_dist:latest"),
    ("Régression logistique (angle)", "wandb-registry-model/part3-logreg:reg_log_ang", "reg_log_ang:latest"),
    ("Régression logistique (distance + angle)", "wandb-registry-model/part3-logreg:reg_log_dist_ang", "reg_log_dist_ang:latest"),
    # Partie 5 : décommenter et compléter quand le modèle est enregistré
    ("Meilleur XGBoost (partie 5)", "wandb-registry-model/part5-best:best", "model-xgb-q3:best"),
    ("Meilleur modèle (partie 6)", "wandb-registry-model/part6-best:best", "model-xgb-all-tuned:latest"),
]

# Ensembles de test : (clé, type de match, titre des figures)
TEST_SETS = [
    ("regular", REGULAR, "saison régulière 2023-24"),
    ("playoffs", PLAYOFFS, "séries 2023-24"),
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="figures/part7", help="dossier des PNG et des tableaux")
    p.add_argument("--no-random", action="store_true", help="ne pas tracer la référence aléatoire")
    p.add_argument("--no-wandb-log", action="store_true",
                   help="ne pas créer de run Wandb (les modèles sont quand même téléchargés de Wandb)")
    p.add_argument("--tabfm-only", action="store_false", help="inclus seulement le modèle de fondation TabFM")
    p.add_argument("--name", default="part7-test-evaluation")
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------
# Modèles
# --------------------------------------------------------------------------------------
# sklearn_compat : les régressions logistiques de la partie 3 ont été sauvegardées avec
# scikit-learn >= 1.8, qui a retiré l'attribut `multi_class`. Notre version (1.7) le lit encore
# dans predict_proba. Pour un problème binaire, "auto" donne exactement le même calcul
# (sigmoïde de la fonction de décision) : les probabilités sont identiques.
def sklearn_compat(model):
    if isinstance(model, LogisticRegression) and not hasattr(model, "multi_class"):
        model.multi_class = "auto"
    return model


# fetch_model : trouve le modèle dans Wandb (registre d'abord, artefact du projet sinon),
# le télécharge et le charge.
def fetch_model(api, run, label, registry_path, fallback, entity, project):
    candidates = [registry_path] + ([f"{entity}/{project}/{fallback}"] if fallback else [])
    # try each location until we find the model; if none are found, exit with an error
    for path in candidates:
        try:
            art = api.artifact(path)
        except Exception as e:  # absent du registre / du projet : on essaie le suivant
            print(f"[{label}] introuvable : {path} ({type(e).__name__})")
            continue
        # Si une exécution wandb est active, enregistre l'artefact dans cette exécution ; sinon, télécharge
        if run is not None:
            run.use_artifact(art)
        folder = Path(art.download())
        # trouve le model dans l'artefact
        files = sorted(folder.glob("*.joblib")) + sorted(folder.glob("*.pkl"))
        if not files:
            raise FileNotFoundError(f"[{label}] aucun fichier .joblib/.pkl dans {path}")
        print(f"[{label}] chargé depuis {path}  ({art.source_name}, {files[0].name})")
        return sklearn_compat(joblib.load(files[0])), path, dict(art.metadata or {})
    raise SystemExit(f"[{label}] aucun artefact trouvé : vérifiez WANDB_ENTITY et l'enregistrement du modèle.")


# predict : chaque modèle reçoit exactement les colonnes vues à l'entraînement
# (feature_names_in_ : ['distance'] pour la LogReg distance, 19 colonnes pour XGBoost...).
def predict(model, df: pd.DataFrame, label: str):
    # recupere les features du modele
    cols = list(getattr(model, "feature_names_in_", []))
    if not cols:
        raise ValueError(f"[{label}] le modèle ne connaît pas ses colonnes (feature_names_in_ absent).")
    # verifie que toutes les colonnes sont présentes dans l'ensemble de test
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"[{label}] colonnes absentes des données de test : {missing}")
    # to_model_dtypes : types que sklearn accepte 
    # on choisi la deuxieme colonne de predict_proba (la probabilité du but)
    return model.predict_proba(to_model_dtypes(df[cols]))[:, 1]


# --------------------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------------------
def load_test(game_type: str) -> pd.DataFrame:
    # charge les tirs 2023-24 avec les caractéristiques de la partie 4 (feat_eng_2)
    df = load_feat_eng_2_df(TEST_SEASON, TEST_SEASON, game_type)
    if df.empty:
        raise SystemExit(f"Aucun tir pour 2023-24 ({game_type}) : les JSON bruts sont-ils téléchargés ?")
    # verifie si c'est vraiment la saison 2023-24
    if not (df["season"].astype(int) == TEST_SEASON).all():
        raise ValueError("Des tirs d'une autre saison que 2023-24 sont dans l'ensemble de test.")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    api = wandb.Api()
    entity = os.environ.get("WANDB_ENTITY") or api.default_entity
    project = os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT)

    run = None
    # commence un wandb run
    if not args.no_wandb_log:
        model_labels = [m[0] for m in MODELS]
        tags = ["part7", "test"]

        if args.tabfm_only:
            models_labels = ["TabFMClassifier"]
            tags = ["part8", "test"]

        run = start_run(args.name, {"test_season": TEST_SEASON, "models": model_labels},
                        job_type="evaluation", tags=tags)

    # 1. download tous les modèles (téléchargés une seule fois, utilisés pour les deux ensembles de test)
    models = {}

    for label, registry_path, fallback in MODELS:
        model, source, meta = fetch_model(api, run, label, registry_path, fallback, entity, project)
        models[label] = (model, source, meta)

    if args.tabfm_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = tabfm_v1_0_0.load(model_type="classification", device=device)
        clf = TabFMClassifier(
            model=model,
            max_num_rows=5_000,  # context rows per ensemble member
            n_estimators=8,  # number of ensemble members
            random_state=0,
        )
        models["TabFMClassifier"] = (clf, None, None)

    # loop a travers les deux datasets de test (saison régulière et séries éliminatoires)
    out_root = Path(args.out)
    for key, game_type, title in TEST_SETS:
        print(f"\n{'=' * 80}\nEnsemble de test : {title}\n{'=' * 80}")
        df = load_test(game_type)
        y = df[TARGET].astype(int).to_numpy()
        print(f"{len(df)} tirs, {y.sum()} buts ({100 * y.mean():.2f} %), {df['game_id'].nunique()} matchs")

        # 2. Génération des prédictions de chaque modèle
        curves = {label: (y, predict(model, df, label)) if label != "TabFMClassifier" else for label, (model, _, _) in models.items()}

        # 3. Tableau de métriques (+ métriques de validation quand l'artefact les contient)
        rows = {}
        for label, (y_true, y_proba) in curves.items():
            m = compute_metrics(y_true, y_proba)
            meta = models[label][2]
            if "val/auc" in meta:
                m["val_auc"] = meta["val/auc"]
                m["val_log_loss"] = meta.get("val/log_loss")
            m["source"] = models[label][1]
            rows[label] = m
        table = pd.DataFrame(rows).T
        print(table.drop(columns="source").to_string(float_format=lambda v: f"{v:.4f}"))

        # 4. Figures
        plot_curves = curves if args.no_random else add_random_baseline(curves, y)
        # Les quatre figures précises sont définies au sein de la fonction make_all_figures() 
        # dans le fichier evaluation.py.
        figures = make_all_figures(plot_curves)
        out = out_root / key
        out.mkdir(parents=True, exist_ok=True)
        for name, fig in figures.items():
            ax = fig.axes[0]
            ax.set_title(f"{ax.get_title()} ({title})")
            fig.savefig(out / f"{name}.png", dpi=150)
        table.to_csv(out / "metrics.csv")
        print(f"Figures : {out.resolve()}")

        # 5. upload les resultats sur Wandb
        if run is not None:
            log_figures(run, figures, prefix=f"test_{key}")
            # upload le tableau de métriques sur Wandb (tableau avec une ligne par modèle)
            run.log({f"test_{key}/metrics": wandb.Table(dataframe=table.reset_index(names="model").astype(str))})
            # sauvegarde les AUC pour chaque modèle et chaque ensemble de test dans le résumé du run
            run.summary.update({f"test_{key}/{label}/auc": rows[label]["auc"] for label in rows})
        for fig in figures.values():
            plt.close(fig)

    if run is not None:
        print(f"\nRun Wandb : {run.url}")
        run.finish()


if __name__ == "__main__":
    main()
