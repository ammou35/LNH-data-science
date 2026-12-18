### Jérémie - Annexe IA - milestone 3

1.	Comment vous avez utilisé l'IA générative
Pour me rappeler la syntaxe à utiliser pour chercher des événements selon deux conditions nécessaires au calcul de xG, pour rendre ma détection de parties vues plus robuste et pour déboguer.
2.	Les risques pour la véracité, l'exactitude et la qualité de votre travail,
Il y a toujours le risque de créer des fonctions qui sont toutes interreliées et qui ne peuvent être utilisées ailleurs, ainsi que le risque de créer du code qui fonctionne mal.
3.	Les mesures concrètes prises pour atténuer ces risques
J’ai testé chaque proposition de code qui me semblait pertinente et je n’ai pas inclus plus que le nécessaire. J’ai questionné l’IA avec un but précis et j’ai seulement intégré ce qui m’aidait à atteindre ce but.
4.	La valeur ajoutée que vous avez vous-même apportée au contenu généré par l'IA, par exemple lorsque vous avez dû intervenir pour corriger ou orienter l'IA générative.
C’est moi qui ai fait la grande majorité du code et c’est de moi que vient la logique derrière, l’Ia était seulement un outil pour aider à rendre un meilleur travail.
### Jérémie
Dis-moi si la partie 2 a du sens en ce qui concerne les xG:
Partie 1:
```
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
```
Partie 2:
```
def show_display(game_id):
# Informations de la partie
new_df, game_info = ping_game(game_id, reset=st.session_state.reset)
# Équipes
st.header(f"{game_info['home_team_name']} vs {game_info['away_team_name']}")
# Numéro de période
if game_info["intermission"] == True:
st.caption(f"Intermission - Temps restant: {game_info['time_left']}")
elif isinstance(game_info["current_period"], int):
st.caption(
f"Période {game_info['current_period']} - Temps restant depuis le dernier événement: {game_info['time_left']}")
else:
st.caption(game_info["current_period"])
# Prédictions
if new_df is not None and not new_df.empty:
probas = st.session_state.client.predict(new_df)
new_df["Prédictions"] = probas["probability"]
col1, col2 = st.columns(2)
# Ajouter les nouvelles lignes au dataframe en mémoire
# Source - https://discuss.streamlit.io/t/adding-a-new-row-to-a-dataframe-with-each-button-click-persistent-dataframe/12799/3
# et https://discuss.streamlit.io/t/button-to-add-new-row-of-inputs/33245/9
st.session_state.df = pd.concat([st.session_state.df, new_df], ignore_index=True) if new_df is not None else st.session_state.df
st.session_state.reset = False
#TODO: chercher les tirs, buts et expected goals PAR ÉQUIPE
if 'Prédictions' in st.session_state.df:
st.header(f"Both teams xG: {st.session_state.df['Prédictions'].sum()}")
preds = st.session_state.df['Prédictions']
xG_home = {preds[["is_home_team"] == True].sum()}
xG_away = {st.session_state.df[["is_home_team"] == False].sum()}
col1.metric(label=f"{game_info['home_team_name']}", value=f"{xG_home} ({game_info['home_team_score']})",
delta=xG_home - game_info['home_team_score'])
col2.metric(label=f"{game_info['away_team_name']}", value=f"{xG_away} ({game_info['away_team_score']})",
delta=xG_away - game_info['away_team_score'])
#TODO: calculer la différence entre les goals et expected goals
st.dataframe(st.session_state.df.drop(columns="is_home_team"))
```
### Claude

L'idée a du sens (additionner les probabilités par équipe donne ses xG), mais le code du calcul ne fonctionne pas :
•	["is_home_team"] == True compare une liste à True, ce qui donne toujours False. preds[False] lève alors une KeyError.
•	preds ne contient que la colonne Prédictions, donc on ne peut pas y filtrer sur is_home_team.
•	Les {...} autour du calcul créent un set, pas un nombre.
Voici une version corrigée :
```
    if 'Prédictions' in st.session_state.df:
        df = st.session_state.df
        st.header(f"Both teams xG: {df['Prédictions'].sum():.2f}")

        is_home = df["is_home_team"].astype("boolean")
        xG_home = df.loc[is_home, "Prédictions"].sum()
        xG_away = df.loc[~is_home, "Prédictions"].sum()

        col1.metric(label=game_info['home_team_name'],
                    value=f"{xG_home:.2f} ({game_info['home_team_score']})",
                    delta=f"{game_info['home_team_score'] - xG_home:.2f}")
        col2.metric(label=game_info['away_team_name'],
                    value=f"{xG_away:.2f} ({game_info['away_team_score']})",
                    delta=f"{game_info['away_team_score'] - xG_away:.2f}")
```
J'ai aussi inversé le delta pour afficher buts - xG. Un nombre positif (en vert) signifie alors que l'équipe marque plus que prévu. Si ton énoncé demande xG - buts, remets l'ordre initial.
À vérifier aussi : quand on change de game_id, st.session_state.df doit être vidé. La partie montrée concatène toujours, même si reset est vrai, donc si ce n'est pas fait ailleurs (par exemple dans ping_game), les xG de deux matchs vont se mélanger.
### Jérémie
Voici le code. Sans l'optimiser, y a-t-il des bugs ou des erreurs possibles lorsqu'on veut par exemple changer de partie, actualiser etc:
```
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
# Reset le dataframe lorsqu'on change de modèle à la partie 3
if reset:
raw_game = get_game(game_id, update=False)
# Chercher seulement les nouveaux événements de la game par une requête
else:
raw_game = get_game(game_id, update=True)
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
#TODO: CHERCHER LES BUTS PAR ÉQUIPE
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
def request_game(game_id: str,
session: requests.Session | None = None,
delay: float = 0.5,
):
resp = (session or requests).get(PBP_URL.format(game_id=game_id), timeout=30)
time.sleep(delay) # wait a bit to avoid hammering the NHL servers
# if the game does not exist, return None
if resp.status_code == 404:
return None
# if the request failed for any other reason, raise an exception
resp.raise_for_status()
return resp
# ------------------------------------------------------------------ one game
# Fetches a single game from the NHL API, caches it, and returns the raw JSON data
def get_game(
game_id: str,
data_dir: str | os.PathLike | None = None,
session: requests.Session | None = None,
delay: float = 0.5,
update: bool = False
) -> dict | None:
path = _cache_path(game_id, data_dir)
# if path exists, load the cached JSON and return it
if path.exists():
# Chercher les données déjà enregistrées
cached_game = json.loads(path.read_text())
# Pour l'application streamlit
if update:
# Faire la requête
resp = request_game(game_id=game_id, session=session, delay=delay)
# Ramener au même format que les données en cache
pinged = resp.json()
# Utiliser les listes d'événements
c_events = cached_game["plays"]
p_events = pinged["plays"]
# Comparer les listes
if len(p_events) == 0:
print("Aucun élément à analyser. Assurez-vous que la partie est commencée.")
elif len(c_events) > len(p_events):
raise Exception("Il semble y avoir plus d'événements déjà sauvegardés que d'événements en direct. Vérifiez votre fichier.")
else:
# Faire une nouvelle liste avec seulement ces événements
new_events = [item for item in p_events if item not in c_events]
# Sauvegarder toute la partie jusqu'ici
path.write_text(json.dumps(pinged))
# Return le dictionnaire de la partie au complet, sauf pour les événements déjà vus
pinged["plays"] = new_events
return pinged
# Si la partie n'était pas encore commencée, on réécrit le fichier à l'appel
if cached_game["gameState"] in ("FUT", "PRE"):
resp = request_game(game_id=game_id, session=session, delay=delay)
# if the request succeeded, parse the JSON, save it to the cache, and return it
data = resp.json()
# Si le partie est commencée ou terminée, on réécrit le fichier
if data["gameState"] not in ("FUT", "PRE"):
path.write_text(json.dumps(data))
return data
else:
return cached_game
resp = request_game(game_id=game_id, session=session, delay=delay)
# if the request succeeded, parse the JSON, save it to the cache, and return it
data = resp.json()
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(data))
return data
```
=======

### Claude
•	Direction d'attaque : infer_attack_direction ne reçoit que les nouveaux tirs, parfois un seul. Si elle déduit la direction à partir de l'ensemble des tirs, distance, angle et les xG pourraient être faux.
•	Tirs perdus : le cache est mis à jour avant la prédiction. Si predict échoue, ces tirs ne reviendront pas au clic suivant.
•	Deux onglets sur le même match : ils partagent le cache, donc chacun peut « voler » des événements à l'autre.
•	Corrections de la LNH : un événement modifié est considéré comme nouveau (doublon), et un événement retiré peut déclencher ton exception.
•	Premier clic : update=False peut afficher une ancienne version du cache jusqu'au clic suivant.
•	game_id inexistant : request_game retourne None, puis resp.json() plante.
La solution la plus simple est de retraiter toute la partie à chaque clic et de remplacer le dataframe. Dans ping_game, remplace le bloc if reset / else par :
```
    resp = request_game(game_id)
    if resp is None:
        raise ValueError(f"Partie introuvable : {game_id}")
    raw_game = resp.json()
```
Il faut aussi importer request_game. Dans show_display, remplace le pd.concat par :
python
    st.session_state.df = new_df if new_df is not None else pd.DataFrame()
Ça règle les six points ci-dessus. Garde errors="ignore" dans le drop pour les parties sans tir. La prédiction sera refaite sur tous les tirs, mais avec une centaine de lignes par match, le coût est négligeable.
Si ton énoncé exige de ne traiter que les nouveaux événements, il faut plutôt conserver dans st.session_state les identifiants (eventId) déjà traités, et vérifier comment la direction d'attaque est calculée.

### Jérémie
avec les changements minimaux proposés, on peut quand même éviter de dédoubler les tirs modifiés par après dans l'API?

### Claude
Oui, en changeant une seule partie de get_game. Actuellement, item not in c_events compare l'événement au complet, donc un tir modifié (coordonnées, joueur, etc.) est considéré comme nouveau et s'ajoute en double. Compare plutôt les eventId :
```
            seen_ids = {event["eventId"] for event in c_events}
            new_events = [item for item in p_events if item["eventId"] not in seen_ids]
```
Cela suppose que la LNH conserve le même eventId quand elle corrige un événement. Il reste deux limites :
•	Tir corrigé : il n'est pas dédoublé, mais ton tableau garde l'ancienne version et son ancien xG.
•	Événement retiré : le tir reste dans ton tableau. De plus, si la liste en direct devient plus courte que le cache, get_game lance ton exception. Comme les identifiants suffisent maintenant à repérer les nouveautés, tu peux supprimer ce elif.

