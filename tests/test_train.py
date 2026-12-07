from src.train import train, split
from src.data import make_raw_dataset


def test_quality_gate():
    _, info = train("logreg", save=False)
    metrics = info["metrics"]
    assert metrics["recall"] >= 0.90
    assert metrics["accuracy"] >= 0.90


def test_reproducibility():
    _, info1 = train("logreg", save=False)
    _, info2 = train("logreg", save=False)
    assert info1["metrics"] == info2["metrics"]


def test_no_leakage():
    df = make_raw_dataset()
    X_tr, X_te, _, _ = split(df)
    assert set(X_tr.index).isdisjoint(set(X_te.index))
