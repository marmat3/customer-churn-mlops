"""
preprocessing.py - Pretraitement COMMUN aux deux membres du binome.

Les deux etudiants (Random Forest et Logistic Regression) importent ce fichier :
ils utilisent ainsi exactement le meme decoupage et les memes regles de
pretraitement, comme l'exige l'enonce.

Lancer ce fichier directement (python src/preprocessing.py) affiche
l'analyse exploratoire (EDA) et sauvegarde quelques graphiques dans outputs/.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Constantes partagees
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

RANDOM_STATE = 42   # graine fixe => meme decoupage chez les deux etudiants
TARGET = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


# ---------------------------------------------------------------------------
# 1. Chargement et nettoyage
# ---------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    """Charge le CSV et corrige ses problemes de qualite."""
    df = pd.read_csv(path)

    # customerID est un identifiant unique : il n'apporte aucune information
    # pour predire le churn (le modele risquerait meme de l'apprendre par coeur).
    df = df.drop(columns=["customerID"])

    # PIEGE 1 : TotalCharges est lue comme du TEXTE car 11 lignes contiennent
    # un espace " " au lieu d'un nombre. On la convertit en numerique ;
    # errors="coerce" transforme ces espaces en NaN (valeurs manquantes).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Ces 11 clients ont tenure = 0 : ils viennent de s'abonner et n'ont encore
    # rien paye. Remplacer par 0 est donc la valeur logique (plutot que la
    # moyenne, qui inventerait un montant).
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Encodage de la variable cible : "Yes" -> 1 (le client part), "No" -> 0.
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    return df


# ---------------------------------------------------------------------------
# 2. Decoupage Train / Validation / Test (60 / 20 / 20)
# ---------------------------------------------------------------------------
def split_data(df):
    """
    - Train (60 %)      : entrainement des modeles pendant Optuna
    - Validation (20 %) : evaluation de chaque trial Optuna (choix des hyperparametres)
    - Test (20 %)       : evaluation FINALE uniquement, jamais vu pendant l'optimisation

    stratify=y garde la meme proportion de churn (~26,5 %) dans chaque ensemble.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # D'abord on isole le test (20 %)...
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    # ...puis on coupe le reste en train (60 % du total) et validation (20 %).
    # 0.25 * 80 % = 20 % du total.
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# 3. Transformations : encodage des categories + normalisation
# ---------------------------------------------------------------------------
def build_preprocessor():
    """
    Renvoie un ColumnTransformer NON entraine. Il sera place dans un Pipeline
    avec le modele, et donc "fit" UNIQUEMENT sur les donnees d'entrainement.
    => pas de fuite de donnees (data leakage) depuis la validation ou le test.
    """
    return ColumnTransformer(
        transformers=[
            # Normalisation : moyenne 0, ecart-type 1 (indispensable pour la
            # Logistic Regression, sans effet negatif pour le Random Forest).
            ("num", StandardScaler(), NUMERIC_FEATURES),
            # One-hot : une colonne 0/1 par modalite. drop="if_binary" garde une
            # seule colonne pour les variables Yes/No. handle_unknown="ignore"
            # evite une erreur si une modalite inconnue apparait plus tard.
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
             CATEGORICAL_FEATURES),
        ]
    )


def get_data():
    """Fonction a importer dans les scripts d'optimisation."""
    df = load_data()
    return split_data(df)


# ---------------------------------------------------------------------------
# Analyse exploratoire (EDA) : python src/preprocessing.py
# ---------------------------------------------------------------------------
def run_eda():
    import matplotlib
    matplotlib.use("Agg")  # sauvegarde des images sans ouvrir de fenetre
    import matplotlib.pyplot as plt
    import seaborn as sns

    raw = pd.read_csv(DATA_PATH)
    print("=== Dimensions ===")
    print(raw.shape)
    print("\n=== Types des colonnes ===")
    print(raw.dtypes)
    print("\n=== Valeurs manquantes (NaN) ===")
    print(raw.isna().sum().sum(), "NaN detecte par pandas...")
    n_blank = (raw["TotalCharges"].astype(str).str.strip() == "").sum()
    print(f"...mais {n_blank} valeurs VIDES cachees dans TotalCharges (espaces)")

    df = load_data()
    print("\n=== Repartition de la cible (Churn) ===")
    print(df[TARGET].value_counts())
    print(f"Taux de churn : {df[TARGET].mean():.1%}  -> classes desequilibrees")

    print("\n=== Statistiques des variables numeriques ===")
    print(df[NUMERIC_FEATURES].describe().round(2))

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    print("\n=== Decoupage ===")
    for name, y_part in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
        print(f"{name:<11}: {len(y_part):>5} lignes | churn = {y_part.mean():.1%}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.countplot(data=df, x=TARGET, ax=axes[0])
    axes[0].set_title("Repartition du churn (0 = reste, 1 = part)")
    sns.histplot(data=df, x="tenure", hue=TARGET, bins=30, ax=axes[1])
    axes[1].set_title("Anciennete (mois) selon le churn")
    sns.countplot(data=df, x="Contract", hue=TARGET, ax=axes[2])
    axes[2].set_title("Type de contrat selon le churn")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda.png", dpi=100)
    print(f"\nGraphiques sauvegardes dans {OUTPUT_DIR / 'eda.png'}")


if __name__ == "__main__":
    run_eda()
