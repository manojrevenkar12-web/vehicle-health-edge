"""Root cause at alert time: which subsystem, from the signal channels and the log families around the alert.

A small multinomial logistic regression (softmax) trained on workshop-confirmed cases from the training fleet. It runs
on the device in microseconds and ships as a few hundred floats. Below a confidence floor it answers "unknown", which is
the right answer for a failure mode it was never trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FAMILIES = ["thermal", "pump", "ecm", "pmic", "tpms", "mediaservice", "lowmemorykiller", "can1", "gnss", "wpa_supplicant", "other"]
UNKNOWN = "unknown"


def family_vector(families: list[str], novel: int) -> np.ndarray:
    v = np.zeros(len(FAMILIES) + 1)
    for f in families:
        v[FAMILIES.index(f) if f in FAMILIES else len(FAMILIES) - 1] += 1
    v[-1] = novel
    return v


def window_features(Z: np.ndarray, F: np.ndarray, fam: np.ndarray | None, i: int, w: int) -> np.ndarray:
    """Over trips (i-w, i]: mean positive z per channel, mean signed standardised feature (which way each signal moved),
    and, when logs are used, mean log1p line counts per family."""
    a = max(0, i - w + 1)
    parts = [np.maximum(Z[a: i + 1], 0).mean(axis=0), F[a: i + 1].mean(axis=0)]
    if fam is not None:
        parts.append(np.log1p(fam[a: i + 1]).mean(axis=0))
    return np.concatenate(parts)


@dataclass
class RootCause:
    classes: list[str]
    W: np.ndarray
    b: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    unknown_below: float

    @classmethod
    def fit(cls, X: np.ndarray, y: list[str], l2: float, unknown_below: float, iters: int = 600, lr: float = 0.5) -> RootCause:
        classes = sorted(set(y))
        Y = np.zeros((len(y), len(classes)))
        Y[np.arange(len(y)), [classes.index(c) for c in y]] = 1
        mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-3)
        Xs = (X - mu) / sd
        W = np.zeros((X.shape[1], len(classes)))
        b = np.zeros(len(classes))
        # class-balanced: each workshop case weighs by the inverse of its class frequency
        wts = (1 / Y.sum(axis=0))[Y.argmax(axis=1)]
        wts = wts / wts.mean()
        for _ in range(iters):
            P = _softmax(Xs @ W + b)
            G = (P - Y) * wts[:, None]
            W -= lr * (Xs.T @ G / len(X) + l2 * W)
            b -= lr * G.mean(axis=0)
        return cls(classes, W, b, mu, sd, unknown_below)

    def proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(((np.atleast_2d(X) - self.mu) / self.sd) @ self.W + self.b)

    def predict(self, x: np.ndarray) -> tuple[str, float]:
        p = self.proba(x)[0]
        j = int(p.argmax())
        return (self.classes[j] if p[j] >= self.unknown_below else UNKNOWN), float(p[j])


def _softmax(A: np.ndarray) -> np.ndarray:
    A = A - A.max(axis=1, keepdims=True)
    E = np.exp(A)
    return E / E.sum(axis=1, keepdims=True)
