from ift6758.data.live_game import ping_game
import streamlit as st
import pandas as pd
import wandb
import os
import joblib
from dotenv import load_dotenv
load_dotenv()

WANDB_API_KEY = os.environ["WANDB_API_KEY"]

# Titre de la page
st.title("Play-by-play de la LNH")

# Sélection de l'espace de travail, des modèles et des versions
espace = st.selectbox("Espace de travail", ["model"], index=0, on_change='ignore', placeholder="Choisissez ou entrez un espace de travail", accept_new_options=True)

models = ["part3-logreg"]
model = st.selectbox("Modèle", models, index=0, on_change='ignore', placeholder="Choisissez ou entrez un modèle", accept_new_options=True)
model_name = st.selectbox("Version", ["distance", "angle", "distance et angle"], index=0, on_change='ignore', placeholder="Choisissez ou entrez une version", accept_new_options=True)

version = 0 if model_name == "distance" else 1 if model_name == "angle" else 2

# Initialiser session_state.reset, utilisée pour ping_game() lorsqu'on change de modèle
# --> permet de sauter le check d'événements vus et recalculer les prédictions lorsqu'on change de modèle
if 'reset' not in st.session_state:
    st.session_state.reset = True

# Télécharger le modèle selon les sélections précédentes
def get_wandb_model(espace, model, version):
    api = wandb.Api()
    artifact_name = f"wandb-registry-{espace}/{model}:v{version}"
    artifact = api.artifact(name = artifact_name)
    modele = joblib.load(artifact.file())

    # Si le modèle est différent de celui en mémoire (modèle changé), on utilise reset=True dans ping_game()
    if 'model' in st.session_state:
        if [i for i in modele.feature_names_in_] != [i for i in st.session_state.model.feature_names_in_]:
            st.session_state.reset = True
        else:
            st.session_state.reset = False
    st.session_state.model = modele

# Bouton pour le téléchargement (équivalent du bouton 'Get model')
st.button(label="Télécharger le modèle Wandb", on_click=get_wandb_model(espace=espace, model=model, version=version))

### TEMPORAIRE ########
st.header(f"(Temporaire) - Reset: {st.session_state.reset}")

# Afficher le modèle choisi et ses caractéristiques
st.header(f"Modèle: {st.session_state.model}, caractéristiques: {[i for i in st.session_state.model.feature_names_in_]}")

# Entrer le game_id
game_id = st.text_input(label="Game ID")

# Initialiser le dataframe qui sera gardé en mémoire
if 'df' not in st.session_state:
    df = pd.DataFrame()
    st.session_state.df = df

# Afficher les informations pertinentes au clic du bouton
def show_display(game_id):
    new_df, game_info = ping_game(game_id, reset=st.session_state.reset)
    st.header(f"{game_info['home_team_name']} vs {game_info['away_team_name']}")
    if game_info["intermission"] == True:
        st.caption(f"Intermission - Temps restant: {game_info['time_left']}")
    else:
        st.caption(f"Période {game_info['current_period']} - Temps restant: {game_info['time_left']}")
    
    modele = st.session_state.model
    if new_df is not None:
        probas = modele.predict_proba(new_df[modele.feature_names_in_])
        new_df["Prédictions"] = pd.Series(probas[:, 1])
    col1, col2 = st.columns(2)

   #TODO: chercher les tirs, buts et expected goals PAR ÉQUIPE
    xG_home = 0
    xG_away = 0
    col1.metric(label=f"{game_info['home_team_name']}", value=f"{xG_home} ({game_info['home_team_score']})", delta=xG_home-game_info['home_team_score'])
    col2.metric(label=f"{game_info['away_team_name']}", value=f"{xG_away} ({game_info['away_team_score']})", delta=xG_away-game_info['away_team_score'])

    # Ajouter les nouvelles lignes au dataframe en mémoire
    # Source - https://discuss.streamlit.io/t/adding-a-new-row-to-a-dataframe-with-each-button-click-persistent-dataframe/12799/3
    # et https://discuss.streamlit.io/t/button-to-add-new-row-of-inputs/33245/9
    st.session_state.df = pd.concat([st.session_state.df, new_df]) if st.session_state.reset == False else new_df

    
    #TODO: calculer la différence entre les goals et expected goals
    st.header(f"Both teams xG: {st.session_state.df['Prédictions'].sum()}")
    st.dataframe(st.session_state.df)

# Bouton pour actualiser (équivalent du bouton 'Ping game')
st.button(label="Actualiser les événements de la partie", on_click=show_display(game_id=game_id if game_id else "2025030127"))