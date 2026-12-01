import numpy as np

from vhe.core.rootcause import FAMILIES, UNKNOWN, RootCause, family_vector, window_features


def test_learns_separable_cases_and_abstains_when_unsure(rng):
    centres = {"a": [3, 0, 0], "b": [0, 3, 0], "c": [0, 0, 3]}
    X = np.concatenate([rng.normal(c, 0.5, (60, 3)) for c in centres.values()])
    y = [k for k in centres for _ in range(60)]
    rc = RootCause.fit(X, y, l2=0.01, unknown_below=0.6)
    assert rc.predict(np.array([3, 0, 0]))[0] == "a"
    assert rc.predict(np.array([0, 0, 3]))[0] == "c"
    assert rc.predict(np.array([1.5, 1.5, 1.5]))[0] == UNKNOWN


def test_feature_never_seen_in_training_has_no_weight(rng):
    X = np.c_[rng.normal(size=(100, 2)), np.zeros(100)]
    y = ["a" if v > 0 else "b" for v in X[:, 0]]
    rc = RootCause.fit(X, y, l2=0.01, unknown_below=0.4)
    assert np.allclose(rc.W[2], 0)


def test_window_and_family_vectors():
    Z = np.array([[1, -2], [3, 0], [5, 1]], float)
    F = np.array([[0.5], [1.5], [2.5]])
    fam = np.ones((3, len(FAMILIES) + 1))
    w = window_features(Z, F, fam, 2, 2)
    assert np.allclose(w[:2], [4, 0.5]) and w[2] == 2.0 and np.allclose(w[3:], np.log(2))
    v = family_vector(["pmic", "pmic", "made-up"], novel=1)
    assert v[FAMILIES.index("pmic")] == 2 and v[FAMILIES.index("other")] == 1 and v[-1] == 1
