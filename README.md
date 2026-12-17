# customer-churn-mlops
TP MLOps – Prédiction du churn client avec Optuna et MLflow

## Étude Logistic Regression (étudiant B)

Script : `src/optuna_logistic_regression.py`

Même structure que l'étude Random Forest : un run parent `study_LogisticRegression`
et un run enfant par trial, dans l'expérience MLflow `Telco_Customer_Churn_Optuna`.

### Lancer l'étude

Démarrer d'abord le serveur dans un autre terminal : `mlflow ui`

```bash
python src/optuna_logistic_regression.py              # 30 trials
python src/optuna_logistic_regression.py --n-trials 3 # test rapide
```

### Hyperparamètres explorés

| Hyperparamètre | Valeurs |
|---|---|
| C | 0,001 à 100 (échelle log) |
| solver | liblinear, lbfgs |
| class_weight | None, balanced |
| penalty | l2 (fixe) |
| max_iter | 1000 (fixe) |

Note : avec scikit-learn 1.10, `penalty` n'existe plus et `C` est déprécié.
Le script utilise `alpha = 1/C` et `l1_ratio = 0`, ce qui donne exactement le même modèle.

### Résultat (validation)

| Modèle | Meilleur trial | F1-score | Meilleurs hyperparamètres |
|---|---|---|---|
| Logistic Regression | trial_1 | 0,6191 | `C=0.006`, `solver=lbfgs`, `class_weight=balanced` |
