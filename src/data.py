import hashlib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from .config import FEATURES, TARGET, RAW_PATH


def make_raw_dataset(path=RAW_PATH):
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame[FEATURES].copy()
    df[TARGET] = (1 - bunch.target).astype(int)      # sklearn : 0 = malin ; on inverse
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_data(path=RAW_PATH):
    return pd.read_csv(path)


def validate_data(df):
    # Retourne la liste des erreurs détectées ([] si les données sont valides).
    errors = []
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        return [f"colonnes manquantes : {missing}"]
    if df[FEATURES + [TARGET]].isna().any().any():
        errors.append("valeurs manquantes détectées")
    # TODO (Exercice 2) : ajouter les trois règles manquantes
    #   a) aucune valeur négative dans les caractéristiques
    if (df[FEATURES] < 0).any().any():
        errors.append("valeurs négatives détectées dans les caractéristiques")
    #   b) la cible est binaire (valeurs dans {0, 1})
    if not df[TARGET].isin([0, 1]).all():
        errors.append("la cible doit contenir seulement 0 ou 1")
    #   c) la part de malins est comprise entre 20 % et 80 %

    part_malins = df[TARGET].mean()
    if not 0.20 <= part_malins <= 0.80:
        errors.append("la part de malins doit être entre 20 % et 80 %")
    return errors


def fingerprint(path=RAW_PATH):
    # TODO (Exercice 1) : retourner l'empreinte SHA-256 (hexadécimal) du fichier,
    sha256 = hashlib.sha256()
    with open(path, "rb") as fichier:
        for bloc in iter(lambda: fichier.read(8192), b""):
            sha256.update(bloc)
    return sha256.hexdigest()
