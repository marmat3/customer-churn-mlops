"""
Optimisation de la Logistic Regression avec Optuna + suivi dans MLflow.

Meme logique que le script Random Forest : une etude Optuna (run parent)
et un run enfant par trial, dans la meme experience MLflow.

Lancer d'abord `mlflow ui` dans un autre terminal, puis :
    python src/optuna_logistic_regression.py              # 30 trials
    python src/optuna_logistic_regression.py --n-trials 3 # test rapide
"""

import argparse
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenetre, on sauvegarde juste les images
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline

from preprocessing import RANDOM_STATE, build_preprocessor, get_data

# liblinear est deprecie depuis sklearn 1.10 mais marche encore,
# on coupe juste le warning qui s'affiche a chaque trial
warnings.filterwarnings("ignore", message=".*solver 'liblinear' was deprecated.*",
                        category=FutureWarning)

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

X_train, X_val, X_test, y_train, y_val, y_test = get_data()

PENALTY = "l2"
MAX_ITER = 1000


def compute_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def log_plots(pipeline, X, y):
    with tempfile.TemporaryDirectory() as tmp:
        roc_path = Path(tmp) / "roc_curve.png"
        RocCurveDisplay.from_estimator(pipeline, X, y)
        plt.title("Courbe ROC")
        plt.savefig(roc_path)
        plt.close()

        cm_path = Path(tmp) / "confusion_matrix.png"
        ConfusionMatrixDisplay.from_estimator(
            pipeline, X, y, display_labels=["Reste (0)", "Part (1)"], cmap="Blues"
        )
        plt.title("Matrice de confusion")
        plt.savefig(cm_path)
        plt.close()

        mlflow.log_artifact(str(roc_path), artifact_path="plots")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")


def build_model(C, solver, class_weight):
    # sklearn 1.10 : plus de parametre penalty et C est deprecie.
    # alpha = 1/C et l1_ratio=0 (= L2) donnent exactement le meme modele.
    return LogisticRegression(
        alpha=1.0 / C,
        l1_ratio=0.0,
        solver=solver,
        class_weight=class_weight,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
    )


def objective(trial):
    # C en echelle log car l'intervalle va de 0.001 a 100
    params = {
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", build_model(**params)),
        ])
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_val)
        y_proba = pipeline.predict_proba(X_val)[:, 1]
        metrics = compute_metrics(y_val, y_pred, y_proba)

        mlflow.log_params({**params, "penalty": PENALTY, "max_iter": MAX_ITER})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, name="model", input_example=X_val.head(3))
        log_plots(pipeline, X_val, y_val)

        trial.set_user_attr("run_id", child_run.info.run_id)

    return metrics["f1_score"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=30)
    args = parser.parse_args()

    with mlflow.start_run(run_name="study_LogisticRegression"):
        study = optuna.create_study(
            study_name="study_LogisticRegression",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(objective, n_trials=args.n_trials)

        best = study.best_trial
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.log_params({"penalty": PENALTY, "max_iter": MAX_ITER})
        mlflow.log_metric("best_f1_score", best.value)
        mlflow.set_tags({
            "model_type": "LogisticRegression",
            "best_trial_number": best.number,
            "best_trial_run_id": best.user_attrs["run_id"],
        })

        # evolution du F1 au fil des trials (partie 5.d du TP)
        ax = optuna.visualization.matplotlib.plot_optimization_history(
            study, target_name="F1-score (validation)"
        )
        ax.set_title("study_LogisticRegression - evolution du F1-score")
        ax.figure.set_size_inches(9, 4.5)
        ax.figure.tight_layout()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f1_evolution.png"
            ax.figure.savefig(path, dpi=110)
            mlflow.log_artifact(str(path), artifact_path="plots")
        plt.close(ax.figure)

    print("\n===== RESULTAT =====")
    print(f"Meilleur trial : trial_{best.number}")
    print(f"F1 (validation) : {best.value:.4f}")
    for k, v in best.params.items():
        print(f"  {k} = {v}")
    print(f"  penalty = {PENALTY}, max_iter = {MAX_ITER} (fixes)")
