from ift6758.data.live_game import ping_game
import streamlit as st
import pandas as pd
from ift6758.serving_client import ServingClient

if "client" not in st.session_state:
    st.session_state.client = ServingClient()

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
if st.button("Télécharger le modèle Wandb"):
    result = st.session_state.client.download_registry_model(espace, model, version)

    if result["success"]:
        artifact_name = result["model_name"]

        # Si il y a eu un changement de modèle, on le change et on reset le dataframe
        if "model_name" in st.session_state:
            if artifact_name != st.session_state.model_name:
                reset_df()
        st.session_state.model_name = artifact_name
    else:
        st.error(result["error"])

# Afficher le modèle utilisé
if "model_name" in st.session_state:
    st.caption(f"Modèle: {st.session_state.model_name}, caractéristiques: "
               f"{st.session_state.client.features}")
# Entrer le game_id
game_id = st.text_input(label="Game ID", on_change=reset_df, args=())

# Afficher les informations pertinentes au clic du bouton
def show_display(game_id):
    # Informations de la partie
    new_df, game_info = ping_game(game_id, reset=st.session_state.reset)

    # ChatGPT utilisé pour debug - Voir annexe IA Jérémie
    if game_info is None:
        st.error("Impossible de récupérer les informations de la partie.")
        return

    # Afficher les équipes
    st.header(f"{game_info['home_team_name']} vs {game_info['away_team_name']}")

    # Période
    if game_info["intermission"] == True:
        st.caption(f"Intermission - Temps restant: {game_info['time_left']}")
    elif isinstance(game_info["current_period"], int):
        st.caption(
            f"Période {game_info['current_period']} - Temps restant depuis le dernier événement: {game_info['time_left']}")
    else:
        st.caption(game_info["current_period"])

    # Ajouter les nouvelles lignes au dataframe en mémoire
    # Source - https://discuss.streamlit.io/t/adding-a-new-row-to-a-dataframe-with-each-button-click-persistent-dataframe/12799/3
    # et https://discuss.streamlit.io/t/button-to-add-new-row-of-inputs/33245/9, https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state
    
    # Prédictions
    if new_df is not None and not new_df.empty:
        probas = st.session_state.client.predict(new_df)
        new_df["Prédictions"] = probas["probability"]

        # Concaténer le nouveau df avec l'ancien
        st.session_state.df = pd.concat(
            [st.session_state.df, new_df], ignore_index=True)
    col1, col2 = st.columns(2)

    st.session_state.reset = False

    # Afficher les xG par équipe selon les prédictions
    if 'Prédictions' in st.session_state.df:
        df = st.session_state.df

        # Claude.IA utilisé pour la syntaxe des conditions - Voir annexe IA Jérémie
        xG_home = df.loc[df["is_home_team"], "Prédictions"].sum()
        xG_away = df.loc[~df["is_home_team"], "Prédictions"].sum()

        col1.metric(label=f"{game_info['home_team_name']}", value=f"{xG_home:.1f} ({game_info['home_team_score']})",
                    delta=f"{xG_home - game_info['home_team_score']:.1f}")
        col2.metric(label=f"{game_info['away_team_name']}", value=f"{xG_away:.1f} ({game_info['away_team_score']})",
                    delta=f"{xG_away - game_info['away_team_score']:.1f}")
    
    # ChatGPT utilisé pour debug - Voir annexe IA Jérémie
    st.dataframe(st.session_state.df.drop(columns="is_home_team", errors="ignore"))

# Bouton pour actualiser (équivalent du bouton 'Ping game')
# Source - https://discuss.streamlit.io/t/buttons-running-a-on-click-function-during-startup-and-runtime/20964
if st.button("Actualiser les événements de la partie",
             disabled="model_name" not in st.session_state or not game_id):
    show_display(game_id)