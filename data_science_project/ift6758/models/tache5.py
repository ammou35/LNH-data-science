
from scipy.stats import loguniform, randint, uniform
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline

import xgboost as xgb
import pandas as pd
import numpy as np


class Tache5:
    def __init__(self, df):
        X = df[[
            "shot_distance", "shot_angle", "game_seconds", "period", "x", "y", "shot_type", "last_event_type",
            "last_event_x", "last_event_y", "time_since_last_event", "distance_from_last_event",
            "rebound", "shot_angle_change", "speed", "pp_elapsed_seconds", "friendly_skaters", "opposing_skaters"
        ]]

        self.X = pd.get_dummies(X, columns=["shot_type", "last_event_type"]).replace([np.inf, -np.inf], np.nan)

        self.y = df["is_goal"]

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=6758
        )

        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        self.models = {}

    def question1(self):
        features = ["shot_distance", "shot_angle"]
        self.clf = xgb.XGBClassifier(random_state=0)
        self.clf.fit(self.X_train[features], self.y_train)

        self.models["XGBoost Q1"] = (
            self.y_val,
            self.clf.predict_proba(self.X_val[features])
        )

        return self.clf.score(self.X_val[features], self.y_val)

    def question2(self):
        params = {
            "learning_rate": loguniform(1e-4, 1),
            "n_estimators": randint(100, 1000),
            "max_depth": randint(1, 20),
            "subsample": uniform(0.5, 0.5)
        }

        self.search_q2 = RandomizedSearchCV(
            xgb.XGBClassifier(random_state=0),
            params,
            n_iter=12,
            cv=self.cv,
            scoring="neg_log_loss",
            random_state=0
        )

        self.search_q2.fit(self.X_train, self.y_train)
        self.best_params_ = self.search_q2.best_params_
        self.clf = self.search_q2.best_estimator_

        self.models["XGBoost Q2"] = (
            self.y_val,
            self.clf.predict_proba(self.X_val)
        )

        return self.clf.score(self.X_val, self.y_val)

    def question3(self, threshold="median"):
        self.clf = Pipeline([
            ("selection", SelectFromModel(
                xgb.XGBClassifier(**self.best_params_, random_state=0),
                threshold=threshold)
            ),
            ("clf", xgb.XGBClassifier(**self.best_params_, random_state=0))
        ])

        scores = cross_val_score(
            self.clf, self.X_train, self.y_train,
            cv=self.cv, scoring="neg_log_loss"
        )
        self.log_loss = -scores.mean()

        self.clf.fit(self.X_train, self.y_train)
        self.selected_features = self.X_train.columns[self.clf.named_steps["selection"].get_support()].tolist()

        self.models["XGBoost Q3"] = (self.y_val, self.clf.predict_proba(self.X_val))

        return self.clf.score(self.X_val, self.y_val)
