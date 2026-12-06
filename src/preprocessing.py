
import pandas as pd


def load_data(path):
    """Charger les donnees depuis un fichier CSV."""
    return pd.read_csv(path)


def explore_data(data):
    """Afficher un apercu et des statistiques descriptives."""
    print("Apercu des donnees :")
    print(data.head())

    print("\nDimensions du dataset :")
    print("Nombre de lignes :", data.shape[0])
    print("Nombre de colonnes :", data.shape[1])

    print("\nValeurs manquantes par colonne :")
    print(data.isnull().sum())

    print("\nInformations sur les donnees :")
    data.info()

    print("\nStatistiques descriptives :")
    print(data.describe())


def check_missing_values(data):
    """Compter les valeurs manquantes par colonne."""
    return data.isnull().sum()


def clean_data(data):
    """Remplacer les valeurs manquantes par la mediane ou le mode."""
    data = data.copy()

    for column in data.columns:
        if data[column].isnull().any():
            if pd.api.types.is_numeric_dtype(data[column]):
                data[column] = data[column].fillna(data[column].median())
            else:
                mode = data[column].mode()
                if not mode.empty:
                    data[column] = data[column].fillna(mode[0])

    return data
