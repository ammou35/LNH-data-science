from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ift6758.models.data import to_model_dtypes

# estimators.py construit la machine pour train

# Modèles qui ont besoin de caractéristiques mises à l'échelle (moyenne 0, écart-type 1) :
# la régression logistique et le réseau de neurones sont sensibles aux échelles
# (distance en dizaines de pieds, game_seconds en milliers). Les arbres (xgb, rf, hgb) ne le sont pas.
NEEDS_SCALING = {"logreg", "mlp"}


# _classifier : crée le classifieur demandé avec des valeurs par défaut raisonnables.
# Les hyperparamètres passés dans params (ex. ceux trouvés par la recherche) remplacent
# les valeurs par défaut : {**defaults, **params} garde la dernière valeur pour chaque clé.
# random_state=seed est mis en dernier pour que chaque exécution donne le même modèle.
def _classifier(name: str, params: dict, seed: int):
    # logistic regression
    if name == "logreg":
        # 1000 iter laisse à l'optimiseur le temps de converger avec beaucoup de colonnes
        return LogisticRegression(**{"max_iter": 1000, **params})
    # xgboost (extreme gradient boosting)
    if name == "xgb":
        # xgboost n'est chargé que si on l'utilise
        from xgboost import XGBClassifier

        defaults = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5,
                    "tree_method": "hist", "eval_metric": "logloss", "n_jobs": -1}  # hist = rapide ; -1 = tous les cœurs
        return XGBClassifier(**{**defaults, **params, "random_state": seed})
    # random forest
    if name == "rf":
        # min_samples_leaf=50 : des feuilles assez grandes pour des probabilités stables
        defaults = {"n_estimators": 300, "min_samples_leaf": 50, "n_jobs": -1}
        return RandomForestClassifier(**{**defaults, **params, "random_state": seed})
    # histogram-based gradient boosting (sklearn)
    if name == "hgb":
        return HistGradientBoostingClassifier(**{**params, "random_state": seed})
    # multi-layer perceptron (sklearn)
    if name == "mlp":
        # deux couches cachées (64 puis 32 neurones) ; early_stopping garde 10 % de
        # l'entraînement pour arrêter dès que le modèle cesse de s'améliorer
        defaults = {"hidden_layer_sizes": (64, 32), "early_stopping": True, "max_iter": 200}
        return MLPClassifier(**{**defaults, **params, "random_state": seed})
    raise ValueError(f"Modèle inconnu : {name}. Choix : logreg, xgb, rf, hgb, mlp")


# Les choix possibles pour --model dans train.py
MODELS = ("logreg", "xgb", "rf", "hgb", "mlp")


# build_model : construit le modèle complet, préparation des données comprise.
# Étapes, dans l'ordre : convertir les types pandas -> préparer chaque groupe de colonnes
# -> classifieur. Le prétraitement est dans le modèle sauvegardé : à la partie 7, on
# recharge le fichier et on appelle predict_proba sur le dataframe de test brut, sans rien
# refaire à la main (et sans risque d'oublier une étape).
def build_model(name: str, numeric: list[str], categorical: list[str], params: dict | None = None,
                calibrate: str | None = None, seed: int = 42) -> Pipeline:
    """Construit le pipeline complet.

    numeric / categorical : listes de colonnes (voir data.split_feature_types).
    calibrate : None, "sigmoid" ou "isotonic" -> enveloppe le modèle dans CalibratedClassifierCV.
    """
    # Colonnes numériques : valeurs manquantes -> médiane, + une colonne 0/1 « était manquant »
    # (add_indicator) pour que le modèle sache quand la valeur a été devinée
    num_steps = [SimpleImputer(strategy="median", add_indicator=True)]
    if name in NEEDS_SCALING:
        num_steps.append(StandardScaler())

    transformers = []

    # remplace les valeurs manquantes par la médiane, puis met à l'échelle si besoin
    if numeric:
        transformers.append(("num", make_pipeline(*num_steps), numeric))
    # transforme en one-hot
    if categorical:
        # Colonnes texte : une colonne 0/1 par valeur (ex. shot_type_wrist, shot_type_slap...)
        # handle_unknown="ignore" : une valeur jamais vue (ex. au test) ne fait pas planter
        # min_frequency=20 : les valeurs très rares sont regroupées en une seule colonne
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical))

    # moins de calls lors du training et validation
    model = Pipeline([
        ("dtypes", FunctionTransformer(to_model_dtypes)),     # 1. types pandas -> types sklearn
        ("prep", ColumnTransformer(transformers)),            # 2. numériques / texte préparés à part
        ("clf", _classifier(name, params or {}, seed)),       # 3. le classifieur
    ])
    if calibrate:
        # Calibration : réajuste les probabilités pour qu'un tir prédit à 20 % devienne
        # vraiment un but environ 1 fois sur 5. cv=3 : apprise sur 3 plis de l'entraînement.
        model = CalibratedClassifierCV(model, method=calibrate, cv=3)
    return model
