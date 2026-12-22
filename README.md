# customer-churn-mlops

TP MLOps – Prédiction du désabonnement client (*Customer Churn*) avec **Optuna** et **MLflow**.

Dataset : [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) – 7 043 clients, 21 colonnes, variable cible `Churn`.

## Organisation du projet

```
customer-churn-mlops/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── src/
│   ├── preprocessing.py              # prétraitement COMMUN (même split pour les deux étudiants)
│   ├── optuna_random_forest.py       # étudiant A : Random Forest
│   ├── optuna_logistic_regression.py # étudiant B : Logistic Regression
│   └── final_evaluation.py           # évaluation finale + Model Registry
├── requirements.txt
└── README.md
```

| Branche | Étudiant | Modèle |
|---|---|---|
| `feat/optuna-random-forest` | A | Random Forest |
| `feat/optuna-logistic-regression` | B | Logistic Regression |

## 1. Installation

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

## 2. Configuration du serveur MLflow

Dans un terminal **dédié** (il doit rester ouvert), depuis la racine du projet :

```bash
conda activate mlflow-env
mlflow ui
```

- Interface et serveur de tracking : <http://127.0.0.1:5000>
- Les scripts s'y connectent avec :
  ```python
  mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
  mlflow.set_experiment("Telco_Customer_Churn_Optuna")
  ```
- Les données de MLflow (`mlflow.db`, `mlartifacts/`, `mlruns/`) sont créées localement et ignorées par Git.

## 3. Prétraitement (commun)

`src/preprocessing.py` :

- suppression de `customerID` ;
- `TotalCharges` : conversion en numérique, 11 valeurs vides (clients avec `tenure = 0`) remplacées par 0 ;
- cible encodée : `Yes` → 1, `No` → 0 (26,5 % de churn, classes déséquilibrées) ;
- découpage stratifié **Train 60 % / Validation 20 % / Test 20 %**, `random_state = 42` ;
- `StandardScaler` (variables numériques) + `OneHotEncoder` (variables catégorielles), dans un `Pipeline` entraîné uniquement sur le train (pas de fuite de données).

Analyse exploratoire : `python src/preprocessing.py` (graphiques dans `outputs/eda.png`).

## 4. Optimisation des hyperparamètres

Chaque script lance une étude Optuna de **30 trials** qui **maximise le F1-score** sur l'ensemble de validation.
Dans MLflow : **1 run parent par étude** et **1 run enfant par trial** (paramètres, 5 métriques, modèle, courbe ROC et matrice de confusion).

```bash
python src/optuna_random_forest.py          # run parent : study_RandomForest
python src/optuna_logistic_regression.py    # run parent : study_LogisticRegression
```

### Étude Logistic Regression (étudiant B)

Script : `src/optuna_logistic_regression.py`, même structure que l'étude Random Forest.

| Hyperparamètre | Valeurs |
|---|---|
| C | 0,001 à 100 (échelle log) |
| solver | liblinear, lbfgs |
| class_weight | None, balanced |
| penalty | l2 (fixe) |
| max_iter | 1000 (fixe) |

Note : avec scikit-learn 1.10, `penalty` n'existe plus et `C` est déprécié.
Le script utilise `alpha = 1/C` et `l1_ratio = 0`, ce qui donne exactement le même modèle.

Test rapide : `python src/optuna_logistic_regression.py --n-trials 3`

## 5. Résultats (validation)

| Modèle | Meilleur trial | F1-score | Meilleurs hyperparamètres |
|---|---|---|---|
| Random Forest | trial_28 | 0,6355 | `n_estimators=122`, `max_depth=19`, `min_samples_split=18`, `min_samples_leaf=4`, `max_features=sqrt`, `class_weight=balanced` |
| Logistic Regression | trial_10 | 0,6265 | `C=0.103`, `solver=lbfgs`, `class_weight=balanced` |

Le Random Forest obtient le meilleur F1 de validation (0,6355 contre 0,6265). Les deux meilleurs modèles utilisent `class_weight=balanced`.

## 6. Évaluation finale et Model Registry

`src/final_evaluation.py` compare les deux études dans MLflow, recharge le modèle du meilleur trial (Random Forest, trial_28), le réentraîne sur **Train + Validation** (5 634 clients), l'évalue **une seule fois sur le Test** (1 409 clients), puis l'enregistre dans le **MLflow Model Registry** sous le nom `telco-churn-best-model`.

| Métrique | Validation (trial_28) | Test (modèle final) |
|---|---|---|
| F1-score | 0,6355 | 0,6324 |
| Recall | 0,7807 | 0,7727 |
| Precision | 0,5358 | 0,5352 |
| ROC-AUC | 0,8352 | 0,8428 |
| Accuracy | 0,7622 | 0,7615 |

Les scores du test sont presque identiques à ceux de la validation : le modèle généralise bien et l'optimisation n'a pas surappris la validation.

## 7. Reproduire le meilleur modèle

1. Installer l'environnement (section 1) et lancer le serveur MLflow (section 2).
2. Lancer les deux études : `python src/optuna_random_forest.py` puis `python src/optuna_logistic_regression.py`. Le split fixe (`random_state=42`) et le `TPESampler(seed=42)` redonnent les mêmes résultats.
3. Lancer `python src/final_evaluation.py` : le modèle final est réentraîné, évalué sur le test et enregistré dans le Model Registry (`telco-churn-best-model`).
4. Pour le réutiliser : `mlflow.sklearn.load_model("models:/telco-churn-best-model/1")`.
