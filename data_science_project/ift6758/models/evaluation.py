from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : fonctionne en script et sur un serveur
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve

# utilise pour tracer les figures et calculer les métriques de performance des modèles.

# Nom de la courbe de référence demandée par l'énoncé (probabilités tirées au hasard)
RANDOM_BASELINE = "Aléatoire (uniforme)"

# Toutes les fonctions de figure reçoivent le même format :
#   curves = {"nom du modèle": (y_vrai, probabilités), ...}
# et tracent une courbe par modèle sur la même figure. Ex. :
#   curves = {"LogReg distance": (y_val, p1), "XGBoost": (y_val, p2)}
#   curves = add_random_baseline(curves, y_val)
#   figs = make_all_figures(curves)          # {"roc": fig, "goal_rate": fig, ...}


# compute_metrics : les chiffres résumés d'un modèle sur un ensemble de tirs.
#   auc       : capacité à classer les tirs dangereux avant les autres (0,5 = hasard, 1 = parfait)
#   log_loss  : qualité des probabilités elles-mêmes (plus bas = mieux) ; la plus importante pour xG
#   brier     : erreur quadratique moyenne des probabilités (plus bas = mieux)
#   accuracy@0.5 : précision si on dit « but » au-dessus de 50 % ; trompeuse ici (voir partie 3)
#   mean_pred vs goal_rate : un modèle bien calibré prédit en moyenne le vrai taux de buts
def compute_metrics(y_true, y_proba) -> dict:
    y_true, y_proba = np.asarray(y_true, dtype=int), np.asarray(y_proba, dtype=float)
    return {
        "auc": roc_auc_score(y_true, y_proba),
        "log_loss": log_loss(y_true, y_proba, labels=[0, 1]),
        "brier": brier_score_loss(y_true, y_proba),
        "accuracy@0.5": float(((y_proba >= 0.5) == y_true).mean()),
        "mean_pred": float(y_proba.mean()),
        "goal_rate": float(y_true.mean()),
        "n": int(len(y_true)),
    }


# add_random_baseline : un modèle qui donne à chaque tir une probabilité au hasard entre 
# 0 et 1. Graine fixe (seed) : la même courbe aléatoire à chaque exécution.
def add_random_baseline(curves: dict, y, seed: int = 0) -> dict:
    """Ajoute la référence demandée : probabilité ~ U(0, 1)."""
    rng = np.random.default_rng(seed)
    return {**curves, RANDOM_BASELINE: (np.asarray(y), rng.uniform(0, 1, len(y)))}


# _percentiles : transforme chaque probabilité en centile (sa position dans le classement).
# Ex. centile 70 = ce tir a une probabilité plus élevée que 70 % des tirs.
# argsort deux fois donne le rang de chaque valeur.
def _percentiles(p):
    """Centile de chaque probabilité (100 = probabilité la plus élevée)."""
    order = np.argsort(np.argsort(p, kind="stable"), kind="stable")
    return 100 * (order + 1) / len(p)


# _style : la référence aléatoire est dessinée en gris pointillé, les modèles en couleur.
def _style(name):
    return {"ls": "--", "color": "gray"} if name == RANDOM_BASELINE else {}


# plot_roc (figure 1) : courbe ROC. Pour chaque seuil possible, la proportion de buts détectés
# (vrais positifs) contre la proportion de non-buts signalés à tort (faux positifs).
# Plus la courbe monte vite à gauche, meilleur est le classement ; l'aire sous la courbe = AUC.
def plot_roc(curves: dict):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y, p):.3f})", **_style(name))
    ax.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="Courbe ROC")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


# plot_goal_rate (figure 2) : taux de buts réel dans chaque tranche de centile (5 % par défaut).
# Un bon modèle a un taux de buts élevé à gauche (tirs jugés les plus dangereux) qui descend
# vers la droite ; le modèle aléatoire donne une ligne plate (~9-10 %, le taux moyen).
# L'axe x va de 100 à 0, comme la figure d'exemple de l'énoncé.
def plot_goal_rate(curves: dict, bin_width: int = 5):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in curves.items():
        y = np.asarray(y)
        # numéro de tranche de chaque tir (0 = centiles 0-5, 19 = centiles 95-100)
        bins = np.minimum((_percentiles(p) - 1e-9) // bin_width, 100 // bin_width - 1).astype(int)
        centers = (np.arange(100 // bin_width) + 0.5) * bin_width  # milieu de chaque tranche
        rate = np.array([y[bins == b].mean() if (bins == b).any() else np.nan for b in range(len(centers))])
        ax.plot(centers, 100 * rate, marker=".", label=name, **_style(name))
    ax.set(xlabel="Centile de probabilité du modèle", ylabel="Taux de buts (%)",
           title="Taux de buts selon le centile", xlim=(100, 0))
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# plot_cumulative_goals (figure 3) : en parcourant les tirs du plus dangereux au moins
# dangereux, quelle proportion de TOUS les buts a-t-on déjà vue ?
# Ex. si 50 % des buts sont dans les 20 % de tirs les mieux notés, le modèle concentre bien
# le danger. Le modèle aléatoire donne une diagonale.
def plot_cumulative_goals(curves: dict):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in curves.items():
        y, p = np.asarray(y), np.asarray(p)
        order = np.argsort(-p, kind="stable")  # du tir le plus « dangereux » au moins dangereux
        cum = np.cumsum(y[order]) / y.sum()    # buts vus jusqu'ici / total des buts
        pct = 100 * (1 - np.arange(len(p)) / len(p))  # centile correspondant (100 -> 0)
        ax.plot(pct, 100 * cum, label=name, **_style(name))
    ax.set(xlabel="Centile de probabilité du modèle", ylabel="Proportion cumulée des buts (%)",
           title="Proportion cumulée des buts", xlim=(100, 0), ylim=(0, 100))
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# plot_calibration (figure 4) : diagramme de fiabilité. Les tirs sont regroupés selon leur
# probabilité prédite (0-10 %, 10-20 %...) ; dans chaque groupe on compare la probabilité
# moyenne prédite à la fraction de vrais buts. Un modèle parfaitement calibré suit la diagonale :
# parmi les tirs prédits à 30 %, 30 % deviennent des buts.
def plot_calibration(curves: dict, n_bins: int = 10, min_count: int = 50):
    """Diagramme de fiabilité + histogramme des probabilités prédites.

    Intervalles égaux de largeur 1/n_bins. Les intervalles qui contiennent moins de
    min_count tirs sont masqués : avec 3 tirs, un seul but fait passer la fraction de 0 à 0,33,
    ce qui donnerait des pics trompeurs dans les probabilités élevées (rares au hockey).
    L'histogramme du bas montre combien de tirs tombent dans chaque intervalle (échelle log).
    """
    fig, (ax, ax_h) = plt.subplots(2, 1, figsize=(6, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], ls=":", color="black", label="Parfaitement calibré")
    edges = np.linspace(0, 1, n_bins + 1)  # bornes des intervalles : 0, 0.1, 0.2... 1
    for name, (y, p) in curves.items():
        y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
        idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)   # intervalle de chaque tir
        counts = np.bincount(idx, minlength=n_bins)               # nombre de tirs par intervalle
        keep = counts >= min_count
        # bincount avec weights = somme par intervalle ; divisée par le nombre = moyenne
        frac = np.bincount(idx, weights=y, minlength=n_bins)[keep] / counts[keep]
        mean_pred = np.bincount(idx, weights=p, minlength=n_bins)[keep] / counts[keep]
        line, = ax.plot(mean_pred, frac, marker="o", label=name, **_style(name))
        # histogramme dans la même couleur que la courbe
        ax_h.hist(p, bins=edges, histtype="step", color=line.get_color(), ls=line.get_linestyle())
    ax.set(ylabel="Fraction de buts", title="Diagramme de fiabilité", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    ax.text(0.98, 0.02, f"intervalles de moins de {min_count} tirs masqués", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color="gray")
    ax_h.set(yscale="log", xlabel="Probabilité prédite moyenne", ylabel="Nb de tirs")
    fig.tight_layout()
    return fig


# make_all_figures : les 4 figures demandées d'un coup, dans un dictionnaire dont les clés
# servent de noms de fichiers (roc.png, goal_rate.png...) et de noms dans Wandb.
def make_all_figures(curves: dict) -> dict:
    return {
        "roc": plot_roc(curves),
        "goal_rate": plot_goal_rate(curves),
        "cumulative_goals": plot_cumulative_goals(curves),
        "calibration": plot_calibration(curves),
    }
