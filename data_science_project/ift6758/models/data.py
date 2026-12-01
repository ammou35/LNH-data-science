from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

# --------------------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------------------
# La colonne à prédire : True/1 si le tir est un but
TARGET = "is_goal"

# Caractéristiques par défaut (partie 2) : utilisées si on ne précise pas --features
DEFAULT_FEATURES = ["distance", "angle", "empty_net"]

# 2023-24 : jeu de test, réservé à la partie 7. load_dataset refuse de le charger avant.
TEST_SEASON = 2023

# Ensembles de caractéristiques nommés : --features part4 au lieu de taper 16 noms.
# Les colonnes sc_* (situationCode) ne servent qu'à la comparaison du bonus : jamais ici,
# sinon le modèle « tricherait » avec l'information que le bonus doit reconstruire.
PART4_FEATURES = [
    "game_seconds", "period", "x", "y", "distance", "angle", "shot_type",       # Q1
    "last_event_type", "last_event_x", "last_event_y",                          # Q2
    "time_since_last_event", "distance_from_last_event",
    "rebound", "angle_change", "speed",                                         # Q3
    "empty_net",                                                                # partie 2
]
BONUS_FEATURES = ["pp_elapsed_seconds", "friendly_skaters", "opposing_skaters"]  # Q4 (bonus)
FEATURE_SETS = {
    "part2": DEFAULT_FEATURES,                     # 3 colonnes
    "part4": PART4_FEATURES,                       # 16 colonnes
    "all": PART4_FEATURES + BONUS_FEATURES,        # 19 colonnes (utilisé par run_part6.py)
}


# --------------------------------------------------------------------------------------
# Quelles colonnes ?
# --------------------------------------------------------------------------------------
# resolve_features : traduit ce qu'on écrit après --features en vraie liste de colonnes.
# Utilisée au début de train.py et feature_selection.py, pour qu'on puisse écrire
# « --features all » ou donner le fichier de la sélection au lieu de taper chaque nom.
def resolve_features(names: list[str]) -> list[str]:
    """Traduit l'argument --features en liste de colonnes.

    --features distance angle      -> ces colonnes telles quelles
    --features all                 -> un ensemble nommé (voir FEATURE_SETS)
    --features runs/x/selected.json -> liste sauvegardée par feature_selection.py

    `names` est toujours une liste, car argparse (nargs="+") en produit une même pour un seul mot.
    """
    # Un seul mot qui est un nom d'ensemble : ex. ["all"] -> les 19 colonnes
    if len(names) == 1 and names[0] in FEATURE_SETS:
        return list(FEATURE_SETS[names[0]])  # list(...) : une copie, pour ne jamais modifier la constante
    # Un seul fichier .json : la sélection faite par feature_selection.py ({"features": [...], ...})
    if len(names) == 1 and names[0].endswith(".json"):
        import json

        return list(json.loads(Path(names[0]).read_text())["features"])
    # Sinon : les noms de colonnes tels qu'écrits
    return list(names)


# --------------------------------------------------------------------------------------
# Quelles données ?
# --------------------------------------------------------------------------------------
# load_dataset : QUELLES données charger. C'est la porte d'entrée des données pour tous les
# scripts de modèles. Selon --data : la partie 4 ("feat_eng_2", recommandé pour la partie 6),
# un fichier déjà préparé, ou la partie 2 par défaut. Refuse toujours la saison de test 2023-24.
def load_dataset(path: str | Path | None = None, start: int = 2016, end: int = 2022,
                 allow_test: bool = False) -> pd.DataFrame:
    """Charge le dataframe d'entraînement.

    path : "feat_eng_2" (dataframe de la partie 4), ou un fichier Parquet/CSV.
           Sinon (None), dataframe de la partie 2.
    start, end : saisons incluses (2016 = 2016-17). Par défaut 2016-2022 : l'entraînement + validation.
    allow_test : garde-fou. Refuse la saison 2023-24 tant qu'on n'est pas à la partie 7.
    """
    if path == "feat_eng_2":  # raccourci : --data feat_eng_2 -> dataframe de la partie 4
        # import ici (et non en haut) : on ne charge le code de la partie 4 que si on en a besoin
        from ift6758.features.feat_eng_2 import load_feat_eng_2_df

        df = load_feat_eng_2_df(start, end)
    elif path is not None:
        # Un fichier déjà préparé : on le lit et on garde seulement les saisons demandées
        path = Path(path)
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        df = df[df["season"].astype(int).between(start, end)]
    else:
        from ift6758.features.feat_eng_1_fast import load_feat_eng_1_df

        # all_columns=True : par défaut la partie 2 ne retourne que les 4 colonnes requises,
        # mais le découpage entraînement/validation a besoin de game_id (et season)
        df = load_feat_eng_1_df(start, end, all_columns=True)

    # Safety guard: regarde si la saison de test est dans le training dataset.
    if not allow_test and (df["season"].astype(int) == TEST_SEASON).any():
        raise ValueError("La saison 2023-24 (test) est dans les données : elle est réservée à la partie 7.")
    # reset_index : index 0, 1, 2... propre après le filtrage (évite des surprises au découpage)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Comment les donner à sklearn ?
# --------------------------------------------------------------------------------------
# split_feature_types : sépare les colonnes en deux groupes, numériques et texte, parce que
# le modèle les prépare différemment (estimators.py). Vérifie aussi que chaque colonne existe.
def split_feature_types(df: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    """Sépare les caractéristiques numériques (bool inclus) des catégorielles (texte).

    Les deux groupes sont traités différemment dans le modèle (voir estimators.py) :
      numériques   -> valeurs manquantes remplacées par la médiane (+ mise à l'échelle si besoin)
      catégorielles -> encodage one-hot (une colonne 0/1 par valeur, ex. shot_type_wrist)
    Ex. ["distance", "shot_type", "rebound"] -> (["distance", "rebound"], ["shot_type"])
    """
    # Erreur claire si une colonne demandée n'existe pas (faute de frappe, mauvais --data...)
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise KeyError(f"Colonnes absentes du dataframe : {missing}. Disponibles : {list(df.columns)}")
    # bool compte comme numérique : True/False deviennent 1/0
    numeric = [f for f in features if is_bool_dtype(df[f]) or is_numeric_dtype(df[f])]
    categorical = [f for f in features if f not in numeric]  # tout le reste : du texte
    # retourne deux listes des noms de colonnes
    return numeric, categorical


# to_model_dtypes : COMMENT donner les données à sklearn. pandas utilise des types qui acceptent
# les valeurs manquantes (boolean, Int64, string) que sklearn ne comprend pas ; on les convertit.
# C'est la première étape à l'intérieur de chaque modèle sauvegardé.
def to_model_dtypes(X: pd.DataFrame) -> pd.DataFrame:
    """Convertit les dtypes pandas « nullable » (boolean, Int64, string...) en types que sklearn accepte.

    Numérique/bool -> float (pd.NA devient NaN). Texte -> object, valeurs manquantes = "missing".
    Ex. empty_net [True, False, <NA>] -> [1.0, 0.0, nan] ; shot_type ["wrist", <NA>] -> ["wrist", "missing"]

    Cette fonction est la PREMIÈRE étape de chaque modèle (FunctionTransformer dans estimators.py). En effet,
    elle est donc sauvegardée avec le modèle, et la partie 7 peut appeler predict_proba directement
    sur le dataframe de test brut.
    Fonction au niveau du module (pas une lambda) pour que le modèle sauvegardé (joblib) puisse être rechargé.
    """
    # dictionaire qui garde les colonnes converties
    out = {}
    for col in X.columns:
        s = X[col]
        if is_bool_dtype(s) or is_numeric_dtype(s):
            # passage par Float64 (nullable) : seul moyen sûr de transformer pd.NA en NaN
            out[col] = s.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        else:
            # on remplace les valeurs manquantes par "missing"
            out[col] = s.astype("string").fillna("missing").to_numpy(dtype=object)
    # dictionnaire converti en dataframe
    return pd.DataFrame(out, index=X.index)


# dataset_hash : une « empreinte » des données, enregistrée dans la config de chaque run Wandb.
# Si deux runs ont la même empreinte, ils ont été entraînés sur exactement les mêmes données.
def dataset_hash(df: pd.DataFrame) -> str:
    """Empreinte du dataframe : permet de vérifier dans Wandb que deux runs ont vu les mêmes données.

    Calcule un hachage par ligne (pandas), puis un SHA-1 de tous ces hachages ; on garde 12 caractères.
    Même données (même ordre) -> même empreinte ; une seule valeur différente -> empreinte différente.
    On n'additionne pas les hachages : sous Windows la somme déborde et devient un nombre décimal.
    """
    import hashlib

    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()  # un entier (hash) par ligne
    return hashlib.sha1(row_hashes.tobytes()).hexdigest()[:12] # un seul hash pour tout le dataframe
