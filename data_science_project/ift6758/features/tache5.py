from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from ift6758.features.tache4 import *

import xgboost as xgb


class Tache5:
    clf = xgb.XGBClassifier()
    FEATURES = []
    TARGET = []

    # def __init__(self):
    #     self.clf = Tache5()
    #     self.FEATURES = []

    def question1(self):
        X_train, X_val, y_train, y_val = None
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(self.clf, X_train, y_train, cv=cv, n_jobs=-1)

        self.clf.fit(X_train, y_train)
        accuracy = self.clf.score()

        return accuracy

    def question2(self):
        # FEATURES = self.FEATURES +
        X_train, X_val, y_train, y_val = None
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(self.clf, X_train, y_train, cv=cv, n_jobs=-1)

        self.clf.fit(X_train, y_train)
        accuracy = self.clf.score()

        return accuracy
