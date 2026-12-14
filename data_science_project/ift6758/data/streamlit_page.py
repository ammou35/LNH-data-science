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
espace = st.selectbox("Espace de travail", ["model"], index=0, placeholder="Choisissez ou entrez un espace de travail")
model = st.selectbox("Modèle", ["part3-logreg"], index=0, placeholder="Choisissez ou entrez un modèle")
version_name = st.selectbox("Version", ["distance", "angle", "distance et angle"], index=0, placeholder="Choisissez ou entrez une version")
version = 0 if version_name == "distance" else 1 if version_name == "angle" else 2

# Réinitialiser le dataframe et les prédictions lorsque le game ID change
def reset_df():
    st.session_state.df = pd.DataFrame()
    st.session_state.reset = True

# Rénitialiser session_state.reset et .df au premier chargement
if 'reset' not in st.session_state or 'df' not in st.session_state:
    reset_df()    

# Télécharger le modèle selon les sélections précédentes
def get_wandb_model(espace, model, version):
    api = wandb.Api()
    artifact_name = f"wandb-registry-{espace}/{model}:v{version}"
    artifact = api.artifact(name=artifact_name)

    # Garder le modèle en mémoire
    st.session_state.model = joblib.load(artifact.file())

    # Si le nom du modèle en mémoire est différent du artifact_name, on le change et on reset le dataframe (il y a eu un changement de modèle)
    if "model_name" in st.session_state:
        if artifact_name != st.session_state.model_name:
            reset_df()
    st.session_state.model_name = artifact_name

# Bouton pour télécharger
st.button("Télécharger le modèle Wandb", on_click=get_wandb_model, args=(espace, model, version))

# Afficher le modèle utilisé
if "model_name" in st.session_state:
    st.caption(f"Modèle: {st.session_state.model_name}, caractéristiques: "
               f"{st.session_state.model.feature_names_in_}")
    
# Entrer le game_id
game_id = st.text_input(label="Game ID", on_change=reset_df, args=())

# Afficher les informations pertinentes au clic du bouton
def show_display(game_id):
    # Informations de la partie
    new_df, game_info = ping_game(game_id, reset=st.session_state.reset)

    # Équipes
    st.header(f"{game_info['home_team_name']} vs {game_info['away_team_name']}")

    # Numéro de période
    if game_info["intermission"] == True:
        st.caption(f"Intermission - Temps restant: {game_info['time_left']}")
    elif isinstance(game_info["current_period"], int):
        st.caption(f"Période {game_info['current_period']} - Temps restant depuis le dernier événement: {game_info['time_left']}")
    else:
        st.caption(game_info["current_period"])

    # Prédictions
    modele = st.session_state.model
    if new_df is not None:
        probas = modele.predict_proba(new_df[modele.feature_names_in_])
        new_df["Prédictions"] = probas[:, 1]
    col1, col2 = st.columns(2)

   #TODO: chercher les tirs, buts et expected goals PAR ÉQUIPE
    xG_home = 0
    xG_away = 0
    col1.metric(label=f"{game_info['home_team_name']}", value=f"{xG_home} ({game_info['home_team_score']})", delta=xG_home-game_info['home_team_score'])
    col2.metric(label=f"{game_info['away_team_name']}", value=f"{xG_away} ({game_info['away_team_score']})", delta=xG_away-game_info['away_team_score'])

    # Ajouter les nouvelles lignes au dataframe en mémoire
    # Source - https://discuss.streamlit.io/t/adding-a-new-row-to-a-dataframe-with-each-button-click-persistent-dataframe/12799/3
    # et https://discuss.streamlit.io/t/button-to-add-new-row-of-inputs/33245/9
    st.session_state.df = pd.concat([st.session_state.df, new_df], ignore_index=True) if new_df is not None else st.session_state.df
    st.session_state.reset = False
    
    #TODO: calculer la différence entre les goals et expected goals
    if 'Prédictions' in st.session_state.df:
        st.header(f"Both teams xG: {st.session_state.df['Prédictions'].sum()}")
    st.dataframe(st.session_state.df)

# Bouton pour actualiser (équivalent du bouton 'Ping game')
# Source - https://discuss.streamlit.io/t/buttons-running-a-on-click-function-during-startup-and-runtime/20964
if st.button("Actualiser les événements de la partie",
             disabled="model" not in st.session_state or not game_id):
    show_display(game_id)