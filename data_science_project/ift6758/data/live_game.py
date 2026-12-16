import numpy as np
import pandas as pd
from IPython.display import display
from ift6758.data import get_game
from ift6758.features.feat_eng_1_fast import _empty_net_from_situation, _shot_rows
from ift6758.data.tidy_data import infer_attack_direction

def ping_game(game_id: str, reset: bool=False) -> dict | None:
    """
    Utilise get_game avec update=True pour transformer les nouveaux tirs en dataframe
    Input: game_id (string)
    Output: df = dataframe avec les 4 colonnes demandées,
            game_info = dictionnaire d'informations de la partie à montrer sur l'application streamlit
    """
    # ChatGPT utilisé pour debug - Voir annexe IA Jérémie
    # Actualiser le json et retourner les nouveaux événements
    raw_game = get_game(game_id, update=True)

    # Retourner tous les événements au changement de modèle ou de game_id
    if reset and raw_game is not None:
        raw_game = get_game(game_id, update=False)

    if raw_game is None:
                return None, None
    
    # Récupérer les informations de la partie
    game_info = {}
    game_info["home_team_name"] = raw_game["homeTeam"]["commonName"]["default"]
    game_info["away_team_name"] = raw_game["awayTeam"]["commonName"]["default"]
    if raw_game["gameState"] in ("FUT", "PRE"):
        game_info["current_period"] = "La partie n'est pas encore commencée."
        game_info["intermission"] = False
        game_info["time_left"] = "-"
    else:
        game_info["current_period"] = raw_game["periodDescriptor"]["number"]
        game_info["intermission"] = raw_game["clock"]["inIntermission"]
        game_info["time_left"] = raw_game["clock"]["timeRemaining"]
    game_info["home_team_score"] = raw_game["homeTeam"]["score"]
    game_info["away_team_score"] = raw_game["awayTeam"]["score"]

    # Récupérer les tirs et buts
    event_list = _shot_rows(raw_game)

    # Ne pas retourner de dataframe si aucun élément à analyser
    if len(event_list) == 0:
        print("Aucun nouveau tir.")
        return None, game_info
    
    # Convertir en dataframe (voir ift6758/features/feat_eng_f1_fast.py pour explications)
    df = pd.DataFrame(event_list)
    df["season"] = game_id[0:4]
    df["is_goal"] = df["event_type"].eq("goal")              
    df["is_home_team"] = df["is_home_team"].astype("boolean")
    df["attack_dir"] = infer_attack_direction(df)
    dx = 89 - df["x"] * df["attack_dir"]
    df["distance"] = np.sqrt(dx**2 + df["y"] ** 2)                
    df["angle"] = np.rad2deg(np.arctan2(np.abs(df["y"]), dx))
    df["empty_net"] = _empty_net_from_situation(df["situation"], df["is_home_team"])

    return df[["is_home_team", "distance", "angle", "is_goal", "empty_net"]], game_info