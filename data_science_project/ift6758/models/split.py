from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Les 4 façons de séparer entraînement / validation (argument --split de train.py)
#   random_games     : 80/20 aléatoire par match (défaut ; toutes les expériences de la partie 6)
#   last_season      : entraînement 2016-2021, validation 2022-23 (« prédire la saison suivante »)
#   alternate_games  : un match sur cinq en validation, dans l'ordre chronologique de chaque saison
#   skip_first_games : comme random_games, mais retire de l'ENTRAÎNEMENT les N premiers matchs
#                      de chaque équipe (idée de l'énoncé : équipes encore en santé en début de saison)
STRATEGIES = ("random_games", "last_season", "alternate_games", "skip_first_games")


# split_train_val : sépare les tirs en entraînement et validation, TOUJOURS par match.
# Deux tirs d'un même match ne sont jamais des deux côtés : ils sont très liés (mêmes équipes,
# même gardien, même soirée), et la validation serait alors trop optimiste.
# Avec la même graine (seed) et la même fraction, on obtient exactement la même validation à
# chaque exécution : c'est ce qui permet de superposer les courbes de plusieurs modèles.
def split_train_val(df: pd.DataFrame, strategy: str = "random_games", val_frac: float = 0.2,
                    seed: int = 42, skip_first_n: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (train, val).

    df : doit contenir game_id et season (et team_id pour skip_first_games).
    val_frac : fraction des matchs en validation (0.2 = 20 %).
    skip_first_n : nombre de premiers matchs retirés par équipe (skip_first_games seulement).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy doit être dans {STRATEGIES}")

    # is_val : une colonne True/False, True = le tir va en validation
    if strategy == "last_season":
        # la dernière saison présente (2022-23) en validation, le reste en entraînement
        last = df["season"].astype(int).max()
        is_val = df["season"].astype(int) == last

    elif strategy == "alternate_games":
        # numéro du match dans sa saison (1, 2, 3...) ; avec val_frac = 0.2, un match sur 5
        step = round(1 / val_frac)
        order = df.groupby("season")["game_id"].rank(method="dense").astype(int)
        is_val = order % step == 0

    else:  # random_games / skip_first_games : même découpage de base, reproductible avec seed
        # GroupShuffleSplit tire des MATCHS au hasard (groups=game_id), pas des tirs
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        _, val_idx = next(gss.split(df, groups=df["game_id"]))  # positions des tirs de validation
        is_val = pd.Series(False, index=df.index)
        is_val.iloc[val_idx] = True

    train, val = df[~is_val], df[is_val]  # ~ = « non » : tout ce qui n'est pas en validation

    if strategy == "skip_first_games":
        # rang du match dans la saison de l'équipe qui tire (1 = 1er match de l'équipe)
        # On ne retire que de l'ENTRAÎNEMENT : la validation reste identique à random_games,
        # donc les résultats restent comparables.
        rank = train.groupby(["season", "team_id"])["game_id"].rank(method="dense")
        train = train[rank > skip_first_n]

    # reset_index : index 0, 1, 2... propres dans chaque partie
    return train.reset_index(drop=True), val.reset_index(drop=True)
