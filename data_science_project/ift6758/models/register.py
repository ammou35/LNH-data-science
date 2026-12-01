"""Lier au registre Wandb des modèles déjà enregistrés par leurs runs d'entraînement.

train.py envoie déjà chaque modèle comme artefact « model-<nom du run> » dans SON run
(ce que l'énoncé demande : « log the models to the experiments »). Ce script les lie ensuite
au registre de modèles, avec des alias informatifs, SANS réentraîner :

    # les modèles de la partie 6 dont on montre les courbes
    uv run python -m ift6758.models.register xgb-all-tuned mlp-all xgb-tuned-isotonic \\
        --collection part6-models --aliases part6

    # le meilleur modèle final (récupéré à la partie 7)
    uv run python -m ift6758.models.register xgb-tuned-isotonic --collection part6-best \\
        --aliases part6 best final

La partie 7 pourra ensuite faire :
    art = run.use_artifact("wandb-registry-model/part6-best:best")
    model = joblib.load(Path(art.download()) / "model.joblib")

Nécessite d'être en ligne (pas WANDB_MODE=offline) et les variables WANDB_ENTITY / WANDB_PROJECT
identiques à celles utilisées pendant l'entraînement.
"""

from __future__ import annotations

import argparse

from ift6758.models.tracking import start_run


# main : pour chaque run donné, retrouve dans Wandb le modèle qu'il a enregistré
# (artefact « model-<nom du run> ») et le lie à une collection du registre de modèles,
# avec des alias (ex. best, part6). Aucun réentraînement : c'est le même fichier.
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="noms des runs (comme dans runs/<nom>/)")
    p.add_argument("--collection", required=True, help="collection du registre, ex. part6-best")
    p.add_argument("--aliases", nargs="*", default=[], help="alias, ex. part6 best final")
    args = p.parse_args(argv)

    run = start_run(f"register-{args.collection}", {"runs": args.runs, "collection": args.collection},
                    job_type="register", tags=["registry"])
    # le registre est sur les serveurs Wandb : impossible hors ligne
    if run.settings._offline:
        raise SystemExit("Le registre exige d'être en ligne : retirez WANDB_MODE=offline.")

    target = f"wandb-registry-model/{args.collection}"
    for name in args.runs:
        # l'artefact du modèle tel qu'enregistré par train.py dans le run d'entraînement
        artifact = run.use_artifact(f"model-{name}:latest")
        # chaque modèle reçoit aussi son propre nom comme alias, pour le retrouver facilement
        run.link_artifact(artifact, target_path=target, aliases=[*args.aliases, name])
        print(f"{name} -> {target}  (alias : {', '.join([*args.aliases, name])})")
    run.finish()


# Exécuté seulement quand on lance le fichier directement (pas lors d'un import)
if __name__ == "__main__":
    main()
