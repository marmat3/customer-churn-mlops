# customer-churn-mlops

TP MLOps – Prédiction du churn client avec Optuna et MLflow



\## Étude Logistic Regression (étudiant B)



Script : `src/optuna\_logistic\_regression.py`

Même structure que l'étude Random Forest : un run parent `study\_LogisticRegression`

et un run enfant par trial, dans l'expérience MLflow `Telco\_Customer\_Churn\_Optuna`.



\### Lancer l'étude



Démarrer d'abord le serveur dans un autre terminal : `mlflow ui`



&#x20;   python src/optuna\_logistic\_regression.py              # 30 trials

&#x20;   python src/optuna\_logistic\_regression.py --n-trials 3 # test rapide



\### Hyperparamètres explorés



| Hyperparamètre | Valeurs |

|---|---|

| C | 0,001 à 100 (échelle log) |

| solver | liblinear, lbfgs |

| class\_weight | None, balanced |

| penalty | l2 (fixe) |

| max\_iter | 1000 (fixe) |



Note : avec scikit-learn 1.10, `penalty` n'existe plus et `C` est déprécié.

Le script utilise `alpha = 1/C` et `l1\_ratio = 0`, ce qui donne exactement le même modèle.



\### Résultat (validation)



| Modèle | Meilleur trial | F1-score | Meilleurs hyperparamètres |

|---|---|---|---|

| Logistic Regression | trial\_1 | 0,6191 | C=0.006, solver=lbfgs, class\_weight=balanced |



