"""Anomaly detectors for listings, with one interface: higher score = more unusual.

Shared by the experiments (ml/product_models.py) and the API, because the saved model contains these
classes. Detectors are fitted WITHOUT labels (unsupervised); labels are only used to compare and tune.
"""
import numpy as np
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

KINDS = ("iforest", "lof", "ocsvm", "autoencoder", "elliptic")


class Detector:
    def __init__(self, kind: str, seed: int = 42, **params):
        assert kind in KINDS, kind
        self.kind, self.seed, self.params = kind, seed, params

    def fit(self, X):
        p, s = self.params, self.seed
        if self.kind == "iforest":
            self.m = IsolationForest(n_estimators=300, random_state=s, n_jobs=-1, **p).fit(X)
        elif self.kind == "lof":
            self.m = LocalOutlierFactor(novelty=True, n_jobs=-1, **p).fit(X)
        elif self.kind == "ocsvm":
            self.m = OneClassSVM(kernel="rbf", **p).fit(X)
        elif self.kind == "autoencoder":
            # Learns to rebuild its own input through a narrow middle layer; unusual rows rebuild badly.
            self.m = MLPRegressor(activation="relu", max_iter=600, random_state=s, **p).fit(X, X)
        else:  # elliptic: robust Gaussian fit, score = Mahalanobis distance
            self.m = MinCovDet(random_state=s, **p).fit(X)
        return self

    def score(self, X):
        if self.kind == "iforest":
            return -self.m.score_samples(X)
        if self.kind == "lof":
            return -self.m.score_samples(X)
        if self.kind == "ocsvm":
            return -self.m.decision_function(X)
        if self.kind == "autoencoder":
            return ((self.m.predict(X) - X) ** 2).mean(axis=1)
        return self.m.mahalanobis(X)


class ProductScorer:
    """median imputer -> standard scaler -> detector. Missing feature values become the training median."""

    def __init__(self, kind: str, seed: int = 42, **params):
        self.imp, self.sc = SimpleImputer(strategy="median"), StandardScaler()
        self.det = Detector(kind, seed, **params)

    def fit(self, X):
        self.det.fit(self.sc.fit_transform(self.imp.fit_transform(X)))
        return self

    def score(self, X):
        return self.det.score(self.sc.transform(self.imp.transform(X)))
