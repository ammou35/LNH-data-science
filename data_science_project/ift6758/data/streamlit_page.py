from ift6758.data.live_game import ping_game
import streamlit as st
import pandas as pd
import wandb
import os
import joblib
from dotenv import load_dotenv
load_dotenv()

# Pris du TP demo_gcp, frontend/app.py
# L'adresse du backend vient de l'environnement : elle change selon l'endroit où l'app tourne.
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8081")

WANDB_API_KEY = os.environ["WANDB_API_KEY"]

st.title("Play-by-play de la LNH")

# Espace de travail, modèles, versions
collection = ["part3-logreg", "part5-best", "part6-models", "part6-best"]
espace = st.selectbox("Espace de travail", ["model"], index=0, on_change='ignore', placeholder="Choisissez ou entrez un espace de travail", accept_new_options=True)
models = ["part3-logreg", "part5-best", "part6-models", "part6-best"]
model = st.selectbox("Modèle", models, index=0, on_change='ignore', placeholder="Choisissez ou entrez un modèle", accept_new_options=True)
version = st.selectbox("Version", ["0", "1", "2", "3"], index=0, on_change='ignore', placeholder="Choisissez ou entrez une version", accept_new_options=True)

# Télécharger le modèle
def get_wandb_model(espace, model, version):
    api = wandb.Api()
    artifact_name = f"wandb-registry-{espace}/{model}:v{version}"
    artifact = api.artifact(name = artifact_name)
    st.session_state.model = joblib.load(artifact.file())
    # TODO: Faire en sorte de reset le dataframe quand on clique

st.button(label="Télécharger le modèle Wandb", on_click=get_wandb_model(espace=espace, model=model, version=version))

# Entrer le game_id
game_id = st.text_input(label="Game ID")
if 'df' not in st.session_state:
    df = pd.DataFrame()
    st.session_state.df = df

# Bouton ping_game
def show_display(game_id):
    new_df, game_info = ping_game(game_id)
    st.header(f"{game_info['home_team_name']} vs {game_info['away_team_name']}")
    if game_info["intermission"] == True:
        st.caption(f"Intermission - Temps restant: {game_info['time_left']}")
    else:
        st.caption(f"Période {game_info['current_period']} - Temps restant: {game_info['time_left']}")
    
    st.header(f"Score: {game_info['home_team_score']} - {game_info['away_team_score']}")

    modele = st.session_state.model
    if new_df is not None:
        probas = modele.predict_proba(new_df[modele.feature_names_in_])
        new_df["Prédictions"] = pd.Series(probas[:, 1])

    # Ajouter les nouvelles lignes au dataframe en mémoire
    # Source - https://discuss.streamlit.io/t/adding-a-new-row-to-a-dataframe-with-each-button-click-persistent-dataframe/12799/3
    # et https://discuss.streamlit.io/t/button-to-add-new-row-of-inputs/33245/9
    st.session_state.df = pd.concat([st.session_state.df, new_df])
    
    #TODO: Trouver le moyen de le calculer par équipe
    #TODO: calculer la différence entre les goals et expected goals
    st.header(f"Both teams xG: {st.session_state.df['Prédictions'].sum()}")
    st.dataframe(st.session_state.df)

st.button(label="Ping game", on_click=show_display(game_id=game_id))
