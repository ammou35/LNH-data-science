from ift6758.features.feat_eng_1_fast import load_feat_eng_1_df
from ift6758.models.tracking import log_figures

import wandb

import os
from dotenv import load_dotenv
load_dotenv()

WANDB_API_KEY = os.environ["WANDB_API_KEY"]

from pathlib import Path
import joblib

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.calibration import CalibrationDisplay
from sklearn.linear_model import LogisticRegression

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

rng = np.random.default_rng(6758)

def save_trained_model(model_name:str, file_name:str, model, df, test_size, start:int, end:int,  # Nom du modèle, nom du fichier en alphanumérique, nom du milestone, années de données
                    project_name:str = "milestone-2",
                    wandb_dir = Path(__file__).resolve().parents[1],                             # Directory de wandb
                    models_dir = Path(__file__).resolve().parent,                                # Directory des modèles, par défaut: même que le script
                    tags:list=["model"], config:dict=None):
    """
    Sauvegarder un modèle entraîné sur les données de df. NÉCESSITE: WANDB_API_KEY=[clé] dans le fichier .env
    
    Input: nom du modèle, nom de sauvegarde, modèle entraîné, DataFrame d'entrainement, test_size, années de données,
    nom du projet wandb, directory de wandb, directory des modèles, tags pour wandb, config pour wandb
    
    Output: Nouvel artifact wandb du modèle
    """ 
    # Créer les directories s'ils n'existent pas
    wandb_dir = Path(wandb_dir)
    models_dir = Path(models_dir)
    wandb_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    wandb.login()
    if config:
        config=config
    else:
        config = {"model_name": file_name,
                  "modèle": model_name,
                 "features": [column for column in df.columns if column != "is_goal"],
                 "df_start": start,
                 "df_end": end,
                 "test_size": test_size
                 }
    run = wandb.init(name=file_name,project=project_name, job_type="train", dir=wandb_dir, config=config)

    # Sauvegarde le modèle localement pour créer un Artifact qui se retrouve sous le projet appelé [project_name]
    artifact_path = f'{models_dir}/{file_name}.pkl'
    joblib.dump(model, artifact_path)
    model_artifact = wandb.Artifact(name=file_name, type="model")
    model_artifact.add_file(artifact_path)
    wandb.log_artifact(model_artifact, tags=tags)

def train_model(clf, model_name:str, file_name:str,                            
                df, start, end, test_size=0.2, 
                to_dict:bool = True,
                save_to_wandb:bool=True, project_name:str="milestone-2", tags:list=["model"]):
    """
    Entraîne un modèle pour prédire les buts selon toutes les colonnes du dataframe donné.

    Input: classificateur avec les paramètres souhaités, nom du modèle sur les figures, nom du fichier de sauvegarde,
    DataFrame d'entrainement avec les années, test_size,
    Si to_dict = True, renvoie un dictionnaire du bon format pour utiliser dans plot_model_figures avec le nom de projet et les tags au besoin

    Output: X et y d'entraînement et de validation, modèle entraîné, probabilités des classes de la colonne cible
    
    """
    X = df.drop(columns="is_goal")
    y = df["is_goal"]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=6758, stratify=y)
    clf.fit(X_train, y_train)
    y_prob_model = clf.predict_proba(X_val)

    # Si on veut sauvegarder le modèle
    if save_to_wandb:
        save_trained_model(model_name=model_name, file_name=file_name, project_name=project_name,
                           model=clf, df=df, start=start, end=end, test_size=test_size, tags=tags)
        wandb.finish()
    # Si on veut juste créer le dictionnaire pour faire les graphiques, on retourne seulement les valeurs nécessaires
    if to_dict:
        return {model_name: (y_val, y_prob_model)}
    
    return X_train, X_val, y_train, y_val, clf, y_prob_model

def train_to_dict(trained_list: list):
    """
    Regrouper les dictionnaires d'entraînement créés par train_model (to_dict=True) de forme: {model_name: (y_val, y_prob_model)}
    Input: liste de dictionnaires provenant des modèles entraînés avec train_model(to_dict=True)
    Output: dictionnaire de forme {nom: (y_val, y_prob_model), nom2: (y_val2, y_prob_model2) ...} pour plot_model_figures
    """
    models_dict = {}
    for each_dict in trained_list:
        for model_name, (y_val, y_prob_model) in each_dict.items():
            models_dict[model_name]=(y_val, y_prob_model)
    return models_dict

def display_roc_curve(y_prob, y_val, model_name: str, ax=None, color='blue'):
  """
  Trace une courbe sans la montrer. display_dummy_curve doit être appelée à la fin.
  Input: y_val (y_test), y_prob avec predict_proba, nom du modèle
  Output: ax qui sera montré une fois que display_dummy_curve() est appelé
  """
  # Tracer la courbe ROC
  curve = metrics.RocCurveDisplay.from_predictions(
      y_val,
      y_prob[:, 1],
      name=model_name,
      plot_chance_level=False,
      despine=True,
      curve_kwargs = {"color": color},
      ax=ax
      )
  
  return curve.ax_

def display_random_curve(y_prob_uniform, y_val, start:int, end:int, ax=None, color='gray'):
  """
  Montrer la courbe ROC du modèle aléatoire uniforme. display_roc_curve doit être appelée avant.
  Input: y_val obtenu par train_test_split, année de début et annnée de fin entrée MANUELLEMENT pour la source des données
  Output: Courbe ROC selon un échantillonage uniforme aléatoire de y
  """
  # Tracer la courbe ROC du modèle aléatoire uniforme
  ax = display_roc_curve(y_prob_uniform, y_val, "Modèle aléatoire uniforme", ax=ax, color=color)
  fig = ax.figure
  fig.suptitle(f"Source des données: API officielle de la LNH (saisons {start}-{start+1} à {end}-{end+1})", x=0.08, y=0, ha="left", fontsize=10, color="gray")
  ax.set(
  xlabel="Taux de faux positifs",
  ylabel="Taux de vrais positifs",
  title=f"Courbe ROC des buts espérés prédits",
  )
  ax.legend()

def plot_model_goal_rate(y_prob_model, y_val, model_name, ax=None, color='blue'):
    """
    Dessiner un graphique qui trace le taux de buts du modèle selon le percentile de prédiction
    Input: y_prob_model, y_val et le nom du modèle pour le graphique
    Output: ax matplotlib pour ensuite tracer avec plt.show()
    """
    prob_df = pd.DataFrame(y_prob_model, y_val).reset_index()
    # Source - https://stackoverflow.com/a/66795617
    # Posted by raphael, modified by community. See post 'Timeline' for change history
    # Retrieved 2026-11-29, License - CC BY-SA 4.0
    prob_df['goal_perc'] = pd.qcut(prob_df[1].rank(method="first"), 101, labels=[i for i in range(0,101)])

    # Regrouper les buts selon le percentile, la moyenne donne les True/True+False
    goal_rate = prob_df.groupby("goal_perc")["is_goal"].mean()*100
    sns.lineplot(x=[i for i in range(0,101)], y=goal_rate, label=model_name, ax=ax, color=color)

    return ax

def plot_model_cumul_goals(y_prob_model, y_val, model_name, ax=None, color='blue'):
    """
    Tracer la proportion de buts cumulée par percentile de but prédit
    Input: ax pour enchaîner les graphiques, y_prob_model, y_val
    """
    prob_df = pd.DataFrame(y_prob_model, y_val).reset_index()
    # Source - https://stackoverflow.com/a/66795617
    # Posted by raphael, modified by community. See post 'Timeline' for change history
    # Retrieved 2026-11-29, License - CC BY-SA 4.0
    prob_df['goal_perc'] = pd.qcut(prob_df[1].rank(method="first"), 101, labels=[i for i in range(0,101)])

    # Nouveau dataframe avec seulement les buts
    cumcount_df = pd.DataFrame(prob_df[prob_df["is_goal"]==True]
                # Garder seulement les colonnes d'intérêt
                .drop(columns=["is_goal",0,1])
                # Compter le nombre de tirs par percentile
                .value_counts()).reset_index().sort_values("goal_perc", ascending=False)
    # Garder le comtpe des buts cumulés
    cumcount_df["cumul_goals"]=cumcount_df["count"].cumsum()
    # Calculer les proportions de buts par percentile
    cumcount_df["goal_proportion"]=cumcount_df["cumul_goals"]/cumcount_df["cumul_goals"].max()
    sns.lineplot(x=cumcount_df["goal_perc"], y=cumcount_df["goal_proportion"], label=model_name, ax=ax, color=color)
    return ax

def plot_model_calibration(y_prob_model, y_val, model_name, ax=None, color='blue'):
    calibration = CalibrationDisplay.from_predictions(y_val, y_prob_model[:, 1], name=model_name, ax=ax, n_bins=20, color=color)
    return calibration    

def plot_model_figures(models_dict,
                       start:int=2016, end:int=2022,
                       save_fig:bool=False, save_name:str="placeholder",
                       save_to_wandb:bool=True, config:dict=None):
    """
    Pour un modèle donné, tracer toutes les courbes requises

    Input: Dictionnaire provenant de train_to_dict: {'nom': (y_val, y_prob), 'nom2': (y_val2, y_prob2) ...};
    start, end: entrée MANUELLE des années de début des premières et dernières saisons utilisées;
    save_fig pour sauvegarder dans le blog (il faut être positionné dans ift6758/models), nom du fichier sauvegardé

    Output: 4 graphiques avec autant de courbes que de modèles dans le dictionnaire d'input
    (ROC, taux de buts par percentile prédit, proportion de buts par percentile prédit, courbe de calibration)
    """

    colors = sns.color_palette("colorblind", n_colors=len(models_dict)+1)
    
    # Courbe ROC
    fig1, ax1 = plt.subplots()

    # Taux de buts par percentile
    fig2, ax2 = plt.subplots()
    ax2.set(ylim=(0,100), xlim=(100,0),
            title="Taux de buts selon la probabilité prédite en percentile",
            ylabel="Taux de buts (%)", xlabel="Percentile de probabilité de but")
    fig2.suptitle(f"Source des données: API officielle de la LNH (saisons {start}-{start+1} à {end}-{end+1})", x=0.05, y=-0.02, ha="left", fontsize=10, color="gray")

    # Buts cumulés par percentile
    fig3, ax3 = plt.subplots()
    ax3.set(ylim=(0,1), xlim=(100,0),
            title="Proportion de buts cumulés selon la probabilité prédite en percentile",
            ylabel="Proportion", xlabel="Percentile de probabilité prédite")   
    fig3.suptitle(f"Source des données: API officielle de la LNH (saisons {start}-{start+1} à {end}-{end+1})", x=0.05, y=-0.02, ha="left", fontsize=10, color="gray")
    
    # Courbes de calibration
    fig4 = plt.figure(figsize=(10, 4+len(models_dict)*2))

    # Grille qui s'ajuste en fonction du nombre de modèles, Claude.IA utilisé (voir annexe Jérémie)
    # models_dict + 1 pour le modèle aléatoire uniforme
    gs = GridSpec(2 + (len(models_dict)+2) // 2, 2)
    ax4 = fig4.add_subplot(gs[:2, :2])
    grid_positions = [(2 + i // 2, i % 2) for i in range(len(models_dict)+1)]
    ax4.set(ylim=(0,1), xlim=(0,1),
            title="Courbe de calibration",
            ylabel="Proportion des positifs", xlabel="Probabilité moyenne prédite")
    fig4.suptitle(f"Source des données: API officielle de la LNH (saisons {start}-{start+1} à {end}-{end+1})", x=0.05, y=-0.02, ha="left", fontsize=10, color="gray")

    # Tracer toutes les courbes pour les modèles
    calibration_displays={}
    for i, (name, (y_val, y_prob_model)) in enumerate(models_dict.items()):
        color = colors[i]
        display_roc_curve(y_prob_model, y_val, name, ax=ax1, color=color)
        plot_model_goal_rate(y_prob_model, y_val, name, ax=ax2, color=color)
        plot_model_cumul_goals(y_prob_model, y_val, name, ax=ax3, color=color)
        calib = plot_model_calibration(y_prob_model, y_val, name, ax=ax4, color=color)
        calibration_displays[name] = calib

    # Ajouter les histogrammes sous la courbe de calibration - source : https://scikit-learn.org/stable/auto_examples/calibration/plot_compare_calibration.html
    for i, (name, (_, _)) in enumerate(list(models_dict.items())):
        row, col = grid_positions[i]
        ax = fig4.add_subplot(gs[row, col])
        ax.hist(
                calibration_displays[name].y_prob,
                range=(0, 1), bins=10, label=name, color=colors[i]
        )
        ax.set(title=name, xlabel="Probabilité moyenne prédite", ylabel="Décompte")  


    # Échantillonage aléatoire de probabilités avec une distribution uniforme
    random_prob = [(1-i, i) for i in rng.uniform(0.00, 1.00, size=len(y_val))]
    y_prob_uniform = np.array(random_prob)
    dummy_name = "Modèle aléatoire uniforme"

    # Tracer les courbes de référence
    display_random_curve(y_val=y_val, y_prob_uniform=y_prob_uniform, start=start, end=end, ax=ax1, color=colors[len(models_dict)])
    plot_model_goal_rate(y_prob_uniform, y_val, model_name=dummy_name, ax=ax2, color=colors[len(models_dict)])
    plot_model_cumul_goals(y_prob_uniform, y_val, model_name=dummy_name, ax=ax3, color=colors[len(models_dict)])
    dummy_calib = plot_model_calibration(y_prob_uniform, y_val, model_name=dummy_name, ax=ax4, color=colors[len(models_dict)])
    
    # Histogramme du modèle aléatoire uniforme
    row, col = grid_positions[len(models_dict)]
    ax = fig4.add_subplot(gs[row, col])
    ax.hist(
            dummy_calib.y_prob,
            range=(0, 1), bins=10, label=dummy_name, color=colors[len(models_dict)]
    )
    ax.set(xlabel="Probabilité moyenne prédite", ylabel="Décompte", title=dummy_name)

    # Layout des histogrammes
    fig4.tight_layout()

    # Grille et légende pour les graphiques autres que la courbe ROC
    for ax in (ax2, ax3, ax4):
        ax.grid()
        ax.legend()

    # Dict que peut afficher wandb
    figs = {"AUC-ROC": fig1, "goal_rate": fig2, "cumul_goals": fig3, "calibration": fig4}

    # Sauvegarder les figures localement pour le blog
    if save_fig:
        # Utilisation de l'IA pour faire un chemin absolu, voir annexe (Jérémie)
        images_dir = Path(__file__).resolve().parents[3] / "data_science_blog" / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        for fig_name, fig in figs.items():
            fig.savefig(images_dir / f"{start}_{end}_{save_name}_{fig_name}.svg", format="svg", bbox_inches="tight")

    # Sauvegarder les figures dans un run sur wandb
    if save_to_wandb:
        if config:
            config=config
        else:
            config = {"milestone_task": save_name,
                  "df_start": start,
                  "df_end": end
                  }
        config["Modèles:"] = [name for name in models_dict.keys()]

        log_figures(run=wandb.init(name=f"{save_name}_comparison", project="milestone-2", job_type="Training", dir=Path(__file__).resolve().parents[1], config=config),
                    figures=figs
        )
    wandb.finish()
    plt.show()

#======================================================================================================================
# Réponse à la question 1 partie 3
if __name__ == "__main__":
    # Chargement du dataframe
    df=load_feat_eng_1_df()

    # Réponse à la question 1 de la partie 3
    X_train1, X_val1, y_train1, y_val1, trained_model1, y_prob_model1 = train_model(LogisticRegression(), "Régression logistique (distance)", file_name=None, df=df.drop(columns=["empty_net", "angle"]), start=2016, end=2022,
                    to_dict=False, save_to_wandb=False, project_name=None, tags=None)

    print()
    print(f"Accuracy du modèle de régression logistique de base selon la colonne 'distance' seulement: {metrics.accuracy_score(y_val1, trained_model1.predict(X_val1))*100:.2f}%")
    print()

    #======================================================================================================================
    # Tracer les graphiques de la partie 3 (EXEMPLE PRATIQUE POUR CRÉER DES FIGURES):
    # Création du models_dict avec train_to_dict et train_model)
    # Voir docstring de train_model. file_name est le nom du modèle sauvegardé, to_dict crée le dictionnaire pour plot_model_figures, save_to_wandb sauvegarde le modèle sur wandb.
    trained_list = list((train_model(clf=LogisticRegression(), model_name="Régression logistique (distance)", file_name="reg_log_dist", df=df.drop(columns=["empty_net", "angle"]), start=2016, end=2022,
                            to_dict=True, save_to_wandb=True, project_name="milestone-2", tags=["model", "part_3", "milestone_2"]),

                        train_model(clf=LogisticRegression(), model_name="Régression logistique (angle)", file_name="reg_log_ang",df=df.drop(columns=["empty_net", "distance"]), start=2016, end=2022,
                            to_dict=True, save_to_wandb=True, project_name="milestone-2", tags=["model", "part_3", "milestone_2"]),

                        train_model(clf=LogisticRegression(), model_name="Régression logistique (distance et angle)", file_name="reg_log_dist_ang", df=df.drop(columns="empty_net"), start=2016, end=2022,
                            to_dict=True, save_to_wandb=True, project_name="milestone-2", tags=["model", "part_3", "milestone_2"])
        ))

    # Concaténer les dictionnaires de chaque modèle pour créer un seul dictionnaire pour plot_model_figures
    models_dict = train_to_dict(trained_list)
    plot_model_figures(models_dict=models_dict, start=2016, end=2022, save_fig=True, save_name="base_models", save_to_wandb=True)

