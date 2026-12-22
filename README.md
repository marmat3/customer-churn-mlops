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
│   └── optuna_logistic_regression.py # étudiant B : Logistic Regression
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
| Logistic Regression | à compléter (30 trials) | à compléter | test à 3 trials : trial_1, F1 = 0,6191 (`C=0.006`, `solver=lbfgs`, `class_weight=balanced`) |

## 6. Reproduire le meilleur modèle

1. Lancer le serveur MLflow (section 2).
2. Lancer les deux études (section 4) : le `TPESampler(seed=42)` et le split fixe rendent les résultats reproductibles.
3. Le meilleur modèle final est réentraîné sur Train + Validation, évalué sur le Test, puis enregistré dans le **MLflow Model Registry** (section à compléter après la comparaison des deux modèles).
