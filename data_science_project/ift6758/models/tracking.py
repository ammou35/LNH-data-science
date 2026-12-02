from __future__ import annotations

import os
from pathlib import Path

import wandb

# Projet Wandb utilisé si la variable d'environnement WANDB_PROJECT n'est pas définie.
# Configuration (variables d'environnement, jamais dans le code) :
#   WANDB_API_KEY  : votre clé (ou `uv run wandb login` une fois)
#   WANDB_ENTITY   : l'espace de l'équipe, ex. IFT6758-2026-A06
#   WANDB_PROJECT  : le projet (défaut : milestone-2)
#   WANDB_MODE=offline pour tester sans internet / sans polluer le projet
DEFAULT_PROJECT = "milestone-2"


# start_run : ouvre un « run » Wandb, c'est-à-dire une entrée dans le projet qui regroupe tout
# ce qu'on enregistre pour une expérience (configuration, métriques, figures, modèle).
# Utilisée par tous les scripts, pour que tous les runs aillent dans le même espace et projet.
def start_run(name: str, config: dict, job_type: str = "train", tags: list[str] | None = None,
              group: str | None = None):
    """name : nom affiché ; config : hyperparamètres, caractéristiques, découpage...
    job_type : type de run (train, compare, register...) ; group : regroupe des runs (ex. part6)."""
    return wandb.init(
        entity=os.environ.get("WANDB_ENTITY"),
        project=os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT),
        name=name, config=config, job_type=job_type, tags=tags, group=group,
    )


# log_figures : envoie un dictionnaire de figures matplotlib dans le run, sous forme d'images.
# Ex. {"roc": fig} avec prefix="val" -> apparaît sous « val/roc » dans Wandb.
def log_figures(run, figures: dict, prefix: str = "val"):
    """Envoie les figures matplotlib comme images (plus fiable que la conversion plotly)."""
    run.log({f"{prefix}/{key}": wandb.Image(fig) for key, fig in figures.items()})


# log_model : sauvegarde le fichier du modèle (.joblib) comme « artefact » dans le run
# (ce que l'énoncé demande : « log the models to the experiments »), et, si demandé,
# le lie au registre de modèles pour que la partie 7 puisse le récupérer.
def log_model(run, model_path: str | Path, artifact_name: str, metadata: dict,
              register_as: str | None = None, aliases: list[str] | None = None):
    """Sauvegarde le modèle dans le run et, si demandé, le lie au registre de modèles.

    register_as : nom de la collection dans le registre (ex. "part6-best"). La partie 7 pourra
    ensuite le récupérer avec run.use_artifact("wandb-registry-model/part6-best:latest").
    metadata : informations attachées au modèle (config, métriques) visibles dans Wandb.
    """
    artifact = wandb.Artifact(artifact_name, type="model", metadata=metadata)
    artifact.add_file(str(model_path))
    logged = run.log_artifact(artifact, aliases=aliases)
    if register_as:
        logged.wait()  # l'artefact doit être enregistré avant d'être lié
        run.link_artifact(logged, target_path=f"wandb-registry-model/{register_as}", aliases=aliases)
    return logged
