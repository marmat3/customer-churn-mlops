"""
final_evaluation.py - Evaluation finale du meilleur modele (TP partie 6).

1. Compare les deux etudes Optuna enregistrees dans MLflow
   (study_RandomForest et study_LogisticRegression) sur leur meilleur F1 de validation.
2. Recupere le meilleur trial de l'etude gagnante et ses hyperparametres
   (on recharge son modele MLflow et on le "clone" : meme configuration, non entraine).
3. Reentraine ce modele sur Train + Validation.
4. L'evalue UNE SEULE FOIS sur le Test, jamais utilise pendant l'optimisation.
5. Enregistre le modele final dans le MLflow Model Registry.

Prerequis : serveur MLflow lance (mlflow ui) et les deux etudes deja executees.
Lancement : python src/final_evaluation.py
"""

import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from preprocessing import get_data

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
EXPERIMENT = "Telco_Customer_Churn_Optuna"
mlflow.set_experiment(EXPERIMENT)
STUDIES = ["study_RandomForest", "study_LogisticRegression"]
REGISTERED_MODEL_NAME = "telco-churn-best-model"
# Necessaire pour recharger un Random Forest sauvegarde au format skops (MLflow 3)
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def best_of_study(study_name):
    """Run parent le plus recent de l'etude + son meilleur F1 et son meilleur trial."""
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=f"tags.mlflow.runName = '{study_name}'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        return None
    parent = runs.iloc[0]
    return {
        "study": study_name,
        "model_type": parent["tags.model_type"],
        "best_f1_validation": parent["metrics.best_f1_score"],
        "best_trial": f"trial_{parent['tags.best_trial_number']}",
        "best_trial_run_id": parent["tags.best_trial_run_id"],
    }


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
        roc_path = Path(tmp) / "test_roc_curve.png"
        RocCurveDisplay.from_estimator(pipeline, X, y)
        plt.title("Courbe ROC (test)")
        plt.savefig(roc_path)
        plt.close()

        cm_path = Path(tmp) / "test_confusion_matrix.png"
        ConfusionMatrixDisplay.from_estimator(
            pipeline, X, y, display_labels=["Reste (0)", "Part (1)"], cmap="Blues"
        )
        plt.title("Matrice de confusion (test)")
        plt.savefig(cm_path)
        plt.close()

        mlflow.log_artifact(str(roc_path), artifact_path="plots")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")


if __name__ == "__main__":
    # 1. Comparaison des deux etudes (validation)
    results = [r for r in (best_of_study(s) for s in STUDIES) if r is not None]
    if not results:
        raise SystemExit("Aucune etude trouvee dans MLflow : lance d'abord les scripts Optuna.")
    comparison = pd.DataFrame(results).sort_values("best_f1_validation", ascending=False)
    print("=== Comparaison des etudes (F1 sur la validation) ===")
    print(comparison[["model_type", "best_trial", "best_f1_validation"]].to_string(index=False))
    winner = comparison.iloc[0]
    print(f"\nModele retenu : {winner['model_type']} ({winner['best_trial']})")

    # 2. Meilleurs hyperparametres : on recharge le modele du meilleur trial
    #    et on le clone (meme configuration, pipeline complet, NON entraine)
    best_trial_model = mlflow.sklearn.load_model(
        f"runs:/{winner['best_trial_run_id']}/model"
    )
    final_pipeline = clone(best_trial_model)
    best_params = mlflow.get_run(winner["best_trial_run_id"]).data.params

    # 3. Reentrainement sur Train + Validation
    X_train, X_val, X_test, y_train, y_val, y_test = get_data()
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])

    with mlflow.start_run(run_name="final_evaluation") as run:
        final_pipeline.fit(X_train_full, y_train_full)

        # 4. Evaluation unique sur le Test
        y_pred = final_pipeline.predict(X_test)
        y_proba = final_pipeline.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, y_pred, y_proba)

        mlflow.log_params(best_params)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metric("validation_f1_score", winner["best_f1_validation"])
        mlflow.set_tags({
            "model_type": winner["model_type"],
            "source_study": winner["study"],
            "source_trial": winner["best_trial"],
            "source_trial_run_id": winner["best_trial_run_id"],
            "trained_on": "train + validation (5634 clients)",
            "evaluated_on": "test (1409 clients)",
        })
        log_plots(final_pipeline, X_test, y_test)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparaison_etudes.csv"
            comparison.to_csv(path, index=False)
            mlflow.log_artifact(str(path))

        model_info = mlflow.sklearn.log_model(
            final_pipeline, name="model", input_example=X_test.head(3),
            skops_trusted_types=TRUSTED_TYPES,
        )

    # 5. Enregistrement dans le Model Registry
    registered = mlflow.register_model(
        model_uri=model_info.model_uri, name=REGISTERED_MODEL_NAME
    )

    print("\n================ RESULTAT FINAL (test) ================")
    for k, v in test_metrics.items():
        print(f"  {k:<10} = {v:.4f}")
    print(f"F1 validation du meilleur trial : {winner['best_f1_validation']:.4f}")
    print(f"Modele enregistre : {registered.name}, version {registered.version}")
