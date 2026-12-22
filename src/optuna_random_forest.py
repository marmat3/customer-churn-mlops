"""
optuna_random_forest.py - Etudiant A : optimisation du Random Forest.

Optuna cherche les meilleurs hyperparametres (30 trials) en maximisant le
F1-score sur l'ensemble de VALIDATION. Chaque trial est enregistre dans MLflow :
  - 1 run PARENT  "study_RandomForest"  (l'etude Optuna complete)
  - 30 runs CHILD "trial_0" ... "trial_29" (un par trial, imbriques dans le parent)

Prerequis : le serveur MLflow doit tourner (mlflow ui) sur http://127.0.0.1:5000
Lancement : python src/optuna_random_forest.py
"""

import argparse
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # genere les images sans ouvrir de fenetre
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline

from preprocessing import RANDOM_STATE, build_preprocessor, get_data

# ---------------------------------------------------------------------------
# 1. Configuration de MLflow (TP partie 3)
# ---------------------------------------------------------------------------
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

# Donnees chargees UNE seule fois (meme decoupage que le binome)
X_train, X_val, X_test, y_train, y_val, y_test = get_data()


# ---------------------------------------------------------------------------
# 2. Fonctions utilitaires
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_proba):
    """Les 5 metriques demandees par l'enonce."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),  # utilise les probabilites
    }


def log_plots(pipeline, X, y, prefix=""):
    """Sauvegarde la courbe ROC et la matrice de confusion comme artefacts MLflow."""
    with tempfile.TemporaryDirectory() as tmp:
        roc_path = Path(tmp) / f"{prefix}roc_curve.png"
        RocCurveDisplay.from_estimator(pipeline, X, y)
        plt.title("Courbe ROC")
        plt.savefig(roc_path)
        plt.close()

        cm_path = Path(tmp) / f"{prefix}confusion_matrix.png"
        ConfusionMatrixDisplay.from_estimator(
            pipeline, X, y, display_labels=["Reste (0)", "Part (1)"], cmap="Blues"
        )
        plt.title("Matrice de confusion")
        plt.savefig(cm_path)
        plt.close()

        mlflow.log_artifact(str(roc_path), artifact_path="plots")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")


# ---------------------------------------------------------------------------
# 3. Fonction objective : appelee par Optuna a CHAQUE trial (TP 4.1.3)
# ---------------------------------------------------------------------------
def objective(trial):
    # a. Optuna propose des hyperparametres dans les intervalles de l'enonce
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }

    # Run CHILD : nested=True le range sous le run parent (TP 4.2)
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        # b. Construction du modele : pretraitement + Random Forest dans un Pipeline
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(
                **params, random_state=RANDOM_STATE, n_jobs=-1
            )),
        ])

        # c. Entrainement sur Train
        pipeline.fit(X_train, y_train)

        # d. Predictions sur Validation
        y_pred = pipeline.predict(X_val)
        y_proba = pipeline.predict_proba(X_val)[:, 1]  # proba de la classe "part"

        # e. Calcul des metriques
        metrics = compute_metrics(y_val, y_pred, y_proba)

        # TP 4.1.4 : enregistrement dans MLflow
        mlflow.log_params(params)                       # a. parametres (dictionnaire)
        mlflow.log_metrics(metrics)                     # b. metriques
        mlflow.sklearn.log_model(                       # c. modele entraine
            pipeline, name="model", input_example=X_val.head(3),
            # MLflow 3 sauvegarde au format securise "skops", qui refuse par
            # defaut la structure interne des arbres. C'est notre propre modele,
            # on declare donc ce type comme fiable.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        log_plots(pipeline, X_val, y_val)               # d. ROC + matrice de confusion

        # On garde l'identifiant du run pour retrouver le meilleur modele ensuite
        trial.set_user_attr("run_id", child_run.info.run_id)

    # Optuna maximise la valeur renvoyee : le F1-score (metrique principale)
    return metrics["f1_score"]


# ---------------------------------------------------------------------------
# 4. Run PARENT + etude Optuna (TP 4.3)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=30)
    args = parser.parse_args()

    with mlflow.start_run(run_name="study_RandomForest") as parent_run:
        study = optuna.create_study(
            study_name="study_RandomForest",   # nom different de celui du binome
            direction="maximize",              # on veut le F1 le plus HAUT
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),  # reproductible
        )
        study.optimize(objective, n_trials=args.n_trials)

        # Resume de l'etude dans le run parent
        best = study.best_trial
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.log_metric("best_f1_score", best.value)
        mlflow.set_tags({
            "model_type": "RandomForest",
            "best_trial_number": best.number,
            "best_trial_run_id": best.user_attrs["run_id"],
        })

        # TP 5.d : evolution du F1-score au fil des trials, enregistree comme
        # artefact du run PARENT. Points = F1 de chaque trial ;
        # ligne = meilleur F1 atteint jusque-la (elle ne peut que monter).
        ax = optuna.visualization.matplotlib.plot_optimization_history(
            study, target_name="F1-score (validation)"
        )
        ax.set_title("study_RandomForest : evolution du F1-score")
        ax.figure.set_size_inches(9, 4.5)
        ax.figure.tight_layout()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f1_evolution.png"
            ax.figure.savefig(path, dpi=110)
            mlflow.log_artifact(str(path), artifact_path="plots")
        plt.close(ax.figure)

    print("\n================ RESULTAT ================")
    print(f"Meilleur trial : trial_{best.number}")
    print(f"F1-score (validation) : {best.value:.4f}")
    print("Meilleurs hyperparametres :")
    for k, v in best.params.items():
        print(f"  {k:<18} = {v}")
