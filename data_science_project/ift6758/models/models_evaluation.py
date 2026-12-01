from ift6758.features.feat_eng_1_fast import load_feat_eng_1_df

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.calibration import CalibrationDisplay
from sklearn.linear_model import LogisticRegression

import matplotlib.pyplot as plt
import seaborn as sns

np.random.default_rng(6758)

def display_roc_curve(y_prob, y_val, model_name: str, ax=None):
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
      ax=ax
      )
  
  return curve.ax_

def display_random_curve(y_prob_uniform, y_val, start:int, end:int, ax=None):
  """
  Input: y_val obtenu par train_test_split, année de début et annnée de fin entrée MANUELLEMENT pour la source des données
  Output: Courbe ROC selon un échantillonage uniforme aléatoire de y
  """
  # Tracer la courbe ROC du modèle aléatoire uniforme
  ax = display_roc_curve(y_prob_uniform, y_val, "Modèle aléatoire uniforme", ax=ax)
  fig = ax.figure
  fig.suptitle(f"Source des données: API officielle de la LNH (saisons {start}-{start+1} à {end}-{end+1})", x=0.08, y=0, ha="left", fontsize=10, color="gray")
  ax.set(
  xlabel="Taux de faux positifs",
  ylabel="Taux de vrais positifs",
  title=f"Courbe ROC des buts espérés prédits",
  )
  ax.legend()

def plot_model_goal_rate(y_prob_model, y_val, model_name, ax=None):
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
    sns.lineplot(x=[i for i in range(0,101)], y=goal_rate, label=model_name, ax=ax)

    return ax

def plot_model_cumul_goals(y_prob_model, y_val, model_name, ax=None):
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
    sns.lineplot(x=cumcount_df["goal_perc"], y=cumcount_df["goal_proportion"], label=model_name, ax=ax)
    return ax

def plot_model_calibration(y_prob_model, y_val, model_name, ax=None):
    calibration = CalibrationDisplay.from_predictions(y_val, y_prob_model[:, 1], name=model_name, ax=ax, n_bins=20)
    return calibration

def train_model(clf, model_name, df, test_size=0.2, to_dict:bool = True):
    """
    Entraîne un modèle pour prédire les buts selon toutes les colonnes du dataframe donné
    Input: classifieur avec les paramètres souhaités, DataFrame, test_size
    Output: X et y d'entraînement et de validation, modèle entraîné, probabilités des classes de la colonne cible
    
    Si to_dict = True, renvoie un dictionnaire du bon format pour utiliser dans plot_model_figures
    """
    X = df.drop(columns="is_goal")
    y = df["is_goal"]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=6758, stratify=y)
    trained_model = clf.fit(X_train, y_train)
    y_prob_model = trained_model.predict_proba(X_val)

    # Si on veut juste créer le dictionnaire pour faire les graphiques, ont retourne seulement les valeurs nécessaires
    if to_dict:
        return {model_name: (y_val, y_prob_model)}

    return X_train, X_val, y_train, y_val, trained_model, y_prob_model

def train_to_dict(trained_list: list):
    """
    Regrouper les dictionnaires d'entraînement créés par train_model (to_dict=True)
    Input: liste de dictionnaires provenant des modèles entraînés avec train_model(to_dict=True)
    Output: dictionnaire de forme {nom: ()}
    """
    models_dict = {}
    for each_dict in trained_list:
        for model_name, (y_val, y_prob_model) in each_dict.items():
            models_dict[model_name]=(y_val, y_prob_model)
    return models_dict
    

def plot_model_figures(models_dict,
                       start:int=2016, end:int=2022, save_fig:bool=False, save_name:str="placeholder"):
    """
    Pour un modèle donné, tracer toutes les courbes requises

    Input: Dictionnaire provenant de train_to_dict: {'nom': (y_val, y_prob)};
    start, end: entrée MANUELLE des années de début des premières et dernières saisons utilisées;
    save_fig pour sauvegarder dans le blog (il faut être positionné dans ift6758/models), nom du fichier sauvegardé

    Output: 4 graphiques avec autant de courbes que de modèles dans le dictionnaire d'input
    (ROC, taux de buts par percentile prédit, proportion de buts par percentile prédit, courbe de calibration)
    """
    # Classificateur aléatoire uniforme pour comparer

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
    fig4, ax4 = plt.subplots()
    ax4.set(ylim=(0,1), xlim=(0,1),
            title="Courbe de calibration",
            ylabel="Proportion des positifs", xlabel="Probabilité moyenne prédite")
    fig4.suptitle(f"Source des données: API officielle de la LNH (saisons {start}-{start+1} à {end}-{end+1})", x=0.05, y=-0.02, ha="left", fontsize=10, color="gray")
    
    for name, (y_val, y_prob_model) in models_dict.items():
        display_roc_curve(y_prob_model, y_val, name, ax=ax1)
        plot_model_goal_rate(y_prob_model, y_val, name, ax=ax2)
        plot_model_cumul_goals(y_prob_model, y_val, name, ax=ax3)
        plot_model_calibration(y_prob_model, y_val, name, ax=ax4)

    # Échantillonage aléatoire de probabilités avec une distribution uniforme
    random_prob = [(1-i, i) for i in np.random.uniform(0.00, 1.00, size=len(y_val))]
    y_prob_uniform = np.array(random_prob)
    dummy_name = "Modèle aléatoire uniforme"

    display_random_curve(y_val=y_val, y_prob_uniform=y_prob_uniform, start=start, end=end, ax=ax1)
    plot_model_goal_rate(y_prob_uniform, y_val, model_name=dummy_name, ax=ax2)
    plot_model_cumul_goals(y_prob_uniform, y_val, model_name=dummy_name, ax=ax3)
    plot_model_calibration(y_prob_uniform, y_val, model_name=dummy_name, ax=ax4)

    for ax in (ax2, ax3, ax4):
        ax.grid()
        ax.legend()
    if save_fig==True:
        figs = {"AUC-ROC": fig1, "goal_rate": fig2, "cumul_goals": fig3, "calibration": fig4}
        for fig_name, fig in figs.items():
            fig.savefig(f"../../../data_science_blog/images/{start}_{end}_{save_name}_{fig_name}.svg", format="svg", bbox_inches="tight")
    return figs

# Tracer les graphiques de la partie 3
# Classifieur de base
clf = LogisticRegression()

# Chargement du dataframe
df=load_feat_eng_1_df()

# Création du models_dict avec train_to_dict et train_model)
trained_list = list((
    train_model(clf, "Régression logistique (distance)", df=df.drop(columns=["empty_net", "angle"]), to_dict=True),
    train_model(clf, "Régression logistique (angle)", df=df.drop(columns=["empty_net", "distance"]), to_dict=True),
    train_model(clf, "Régression logistique (distance et angle)", df=df.drop(columns="empty_net"), to_dict=True)
    ))

models_dict = train_to_dict(trained_list)

plot_model_figures(models_dict=models_dict, start=2016, end=2022, save_fig=True, save_name="base_models")
plt.show()