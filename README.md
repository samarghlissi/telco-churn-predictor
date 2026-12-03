# Telco Churn Predictor

Prédiction du départ des clients d'un opérateur télécom : un projet de Machine Learning de bout en bout.

Projet de Machine Learning de bout en bout (classification supervisée) : prédire quels clients d'un opérateur télécom risquent de résilier leur abonnement, comprendre pourquoi, et aider à décider qui contacter.

**Technologies :** Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib, joblib, Streamlit

---

## 1. Problème et utilité

Une entreprise à abonnement (télécom, banque, assurance, streaming, salle de sport) perd chaque mois des clients qui résilient : c'est le **churn**. Chaque départ est un revenu perdu pendant des années, et garder un client coûte en général bien moins cher qu'en trouver un nouveau. Mais l'entreprise ne peut pas contacter tous ses clients avec une offre : cela coûterait cher et dérangerait ceux qui sont satisfaits.

Ce projet entraîne un modèle qui répond à trois questions :

1. **Qui risque de partir ?** Chaque client reçoit une probabilité de départ.
2. **Pourquoi ?** Le projet identifie les facteurs qui expliquent les départs.
3. **Qui contacter ?** Un arbitrage de coûts permet de choisir le seuil de décision.

Utilisation type en entreprise : chaque mois, le modèle classe les clients du plus au moins risqué, et l'équipe marketing contacte ceux qui dépassent le seuil avec une action adaptée (remise, changement de contrat, appel du service client).

## 2. Données

**Telco Customer Churn** (IBM), disponible sur Kaggle : <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>

| Groupe | Colonnes | Signification |
|---|---|---|
| Identité | `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents` | Profil du client |
| Ancienneté | `tenure` | Nombre de mois depuis son arrivée |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | Services souscrits |
| Contrat | `Contract`, `PaperlessBilling`, `PaymentMethod` | Engagement et paiement |
| Facturation | `MonthlyCharges`, `TotalCharges` | Montants mensuel et cumulé |
| **Cible** | `Churn` | Le client est-il parti (Yes / No) |

- 7 043 clients, 21 colonnes.
- Environ **un quart** des clients sont partis : les classes sont **déséquilibrées**, ce qui conditionne les choix de métriques et de modèles (voir sections 6.6 et 6.7).
- Le fichier CSV n'est pas inclus dans ce dépôt : télécharge-le sur Kaggle et place-le à la racine du projet.

## 3. Structure du projet

Chaque étape est un fichier indépendant : il lit les résultats de l'étape précédente et enregistre les siens.

```
.
├── 01_exploration.py       # Explorer les données
├── 02_nettoyage.py         # Nettoyer les données
├── 03_separation.py        # Séparer entraînement et test
├── 04_baseline.py          # Modèles de référence
├── 05_modeles.py           # Comparer 3 modèles
├── 06_seuil.py             # Choisir le seuil de décision
├── 07_interpretation.py    # Expliquer le modèle
├── 08_sauvegarde.py        # Sauvegarder le meilleur modèle
├── 09_demo.py              # Démo web (Streamlit)
├── requirements.txt
├── donnees/                # Généré : données intermédiaires
└── resultats/              # Généré : tableaux, graphiques, modèles
```

| Fichier | Lit | Produit |
|---|---|---|
| `01_exploration.py` | CSV Kaggle | `resultats/01_exploration.png` |
| `02_nettoyage.py` | CSV Kaggle | `donnees/data_propre.csv` |
| `03_separation.py` | `data_propre.csv` | `donnees/train.csv`, `donnees/test.csv` |
| `04_baseline.py` | `train.csv`, `test.csv` | Affichage console |
| `05_modeles.py` | `train.csv`, `test.csv` | `resultats_modeles.csv`, `modeles.joblib`, `02_evaluation.png` |
| `06_seuil.py` | `modeles.joblib`, `test.csv` | `seuils_cout.csv`, `03_seuil_cout.png`, `seuil.json` |
| `07_interpretation.py` | `modeles.joblib`, `test.csv` | `importance_variables.csv`, `04_importance_variables.png`, `05_shap.png` |
| `08_sauvegarde.py` | `modeles.joblib`, `resultats_modeles.csv` | `churn_model.joblib` |
| `09_demo.py` | `churn_model.joblib` | Application web |

## 4. Installation

```bash
python -m pip install -r requirements.txt
```


## 5. Utilisation

1. Placer `WA_Fn-UseC_-Telco-Customer-Churn.csv` à la racine du projet.
2. Lancer les fichiers **dans l'ordre**, un par un :

```bash
python 01_exploration.py
python 02_nettoyage.py
python 03_separation.py
python 04_baseline.py
python 05_modeles.py
python 06_seuil.py
python 07_interpretation.py
python 08_sauvegarde.py
```




## 6. Méthodologie détaillée

### 6.1 Exploration (`01_exploration.py`)

L'exploration sert à comprendre le problème avant de modéliser, à repérer les anomalies et à formuler des hypothèses. Le script calcule :

- le taux de churn global ;
- le taux de churn selon le **type de contrat** ;
- le taux de churn selon l'**ancienneté**, regroupée en tranches de mois (0-6, 7-12, 13-24, 25-48, 49-72) avec `pandas.cut` ;
- le taux de churn selon la **facture mensuelle**, découpée en 4 tranches de même effectif avec `pandas.qcut`.

Les résultats sont tracés dans un graphique à trois panneaux enregistré dans `resultats/`.

### 6.2 Nettoyage (`02_nettoyage.py`)

| Action | Raison |
|---|---|
| Conversion de `TotalCharges` en nombre (`pd.to_numeric`), cases vides remplacées par 0 | La colonne est du texte car les clients tout neufs n'ont encore rien payé : 0 est cohérent avec une ancienneté de 0 mois |
| Suppression de `customerID` | Identifiant unique sans information utile, qui pourrait pousser le modèle à apprendre par cœur |
| `Churn` converti en 1 (parti) et 0 (resté) | Les modèles travaillent avec des nombres |

### 6.3 Séparation entraînement et test (`03_separation.py`)

Le modèle est entraîné sur une partie des clients et évalué sur des clients qu'il n'a **jamais vus**, sinon on mesurerait sa capacité à réciter et non à prédire.

- 80 % entraînement, 20 % test (`train_test_split`)
- **Séparation stratifiée** (`stratify=y`) : la proportion de clients partis est la même dans les deux parties
- `random_state=42` pour des résultats reproductibles
- Le jeu de test ne sert qu'à évaluer, jamais à entraîner

### 6.4 Préparation des variables (`04_baseline.py` et `05_modeles.py`)

Les modèles ne comprennent que des nombres. La préparation est assemblée avec `ColumnTransformer` et `Pipeline` de scikit-learn :

| Type de variable | Méthode | Effet |
|---|---|---|
| Numériques (`tenure`, `MonthlyCharges`, `TotalCharges`) | `StandardScaler` | Centre et réduit : `(x - moyenne) / écart-type` |
| Catégorielles (contrat, services...) | `OneHotEncoder(handle_unknown="ignore")` | Une colonne 0/1 par catégorie ; une catégorie inconnue en production est ignorée au lieu de provoquer une erreur |

Le **Pipeline** enchaîne préparation et modèle en un seul objet. Les transformations sont apprises **uniquement sur le jeu d'entraînement**, ce qui évite la **fuite de données** (data leakage), et l'objet complet se sauvegarde et se déploie d'un bloc.

### 6.5 Modèles de référence (`04_baseline.py`)

Avant d'essayer des modèles complexes, on fixe une barre à dépasser :

1. **Modèle « idiot »** (`DummyClassifier(strategy="most_frequent")`) : répond toujours « le client reste ». Il obtient environ 73 % d'accuracy mais un recall de 0 %, car il ne détecte aucun départ. Cette démonstration montre pourquoi l'accuracy est trompeuse ici.
2. **Régression logistique** : modèle simple et interprétable, qui sert de vraie baseline.

### 6.6 Algorithmes comparés (`05_modeles.py`)

| Algorithme | Principe | Réglages utilisés |
|---|---|---|
| **Régression logistique** | Modèle linéaire : somme pondérée des variables transformée en probabilité par la fonction sigmoïde. Rapide, stable, interprétable. | `max_iter=1000`, `class_weight="balanced"` |
| **Random Forest** | Ensemble d'arbres de décision, chacun entraîné sur un échantillon aléatoire des clients et un sous-ensemble aléatoire de variables ; la prédiction est la moyenne des arbres. Robuste, capture les relations non linéaires. | `n_estimators=300`, `class_weight="balanced"`, `random_state=42` |
| **XGBoost** | Gradient boosting : les arbres sont construits l'un après l'autre, chacun corrigeant les erreurs de l'ensemble précédent. Souvent très performant sur données tabulaires. | `n_estimators=300`, `learning_rate=0.05`, `max_depth=4`, `scale_pos_weight` = clients restés / clients partis |

**Gestion du déséquilibre :** `class_weight="balanced"` pondère chaque classe de façon inversement proportionnelle à sa fréquence ; `scale_pos_weight` joue le même rôle pour XGBoost. La classe rare (clients partis) compte ainsi davantage pendant l'entraînement.

Le meilleur modèle est désigné par son **ROC-AUC** sur le jeu de test.

### 6.7 Métriques d'évaluation

La **matrice de confusion** compte quatre cas : vrais négatifs, faux positifs (client contacté alors qu'il ne partait pas), faux négatifs (départ raté) et vrais positifs (départ détecté).

| Métrique | Formule ou idée | Question à laquelle elle répond |
|---|---|---|
| **Recall** | VP / (VP + FN) | Parmi les clients qui partent vraiment, combien en détecte-t-on ? |
| **Precision** | VP / (VP + FP) | Parmi les clients signalés, combien partent vraiment ? |
| **F1** | 2 x P x R / (P + R) | Quel compromis entre precision et recall ? |
| **ROC-AUC** | Aire sous la courbe ROC | Le modèle classe-t-il bien les clients du plus au moins risqué ? 1 = parfait, 0,5 = hasard. Indépendant du seuil. |
| **Accuracy** | Bonnes prédictions / total | Trompeuse ici à cause du déséquilibre |

Pour le churn, le **recall** et le **ROC-AUC** sont les plus importants : rater un client qui part coûte cher.

### 6.8 Choix du seuil de décision (`06_seuil.py`)

Par défaut, un modèle prédit « part » si la probabilité dépasse 0,5. Ce seuil n'a rien de sacré : c'est une décision business.

- Seuil **bas** : plus de départs détectés, mais plus de clients contactés pour rien.
- Seuil **haut** : peu de contacts, mais plus de départs ratés.

Le script balaie les seuils de 0,10 à 0,90 (pas de 0,05) et calcule un coût total :

```
coût = (départs ratés x coût d'un client perdu) + (clients contactés x coût d'un contact)
```

Les montants par défaut (500 et 50) sont des **hypothèses d'exemple**, modifiables en tête du fichier. Une vraie entreprise utiliserait ses propres chiffres. Le seuil au coût minimal est enregistré dans `resultats/seuil.json`.

### 6.9 Interprétation (`07_interpretation.py`)

Un modèle qui prédit sans expliquer est difficile à utiliser : le marketing veut savoir quoi faire, pas seulement qui cibler.

- **Importance par permutation** (`sklearn.inspection.permutation_importance`) : on mélange au hasard une colonne du jeu de test et on mesure de combien le ROC-AUC baisse. Plus la baisse est forte, plus la variable est importante. La mesure est répétée 5 fois. Elle fonctionne avec n'importe quel modèle et se lit sur les colonnes d'origine.
- **SHAP** (si installé), appliqué au modèle XGBoost avec `TreeExplainer` : il s'appuie sur les valeurs de Shapley de la théorie des jeux et calcule, pour chaque client, la contribution de chaque variable à la prédiction. Le graphique résumé montre la **direction** de l'effet de chaque variable.
- Le script affiche les **trois facteurs les plus influents**.

### 6.10 Sauvegarde et démo (`08_sauvegarde.py`, `09_demo.py`)

- `08_sauvegarde.py` sauvegarde le meilleur modèle (Pipeline complet) avec `joblib` et affiche le tableau des résultats.
- `09_demo.py` charge ce modèle dans une application **Streamlit** : on saisit les informations d'un client et on obtient sa probabilité de départ. Le fichier se relance tout seul avec Streamlit quand on l'exécute directement.

## 7. Résultats

Résultats sur le jeu de test (1 409 clients, soit 20 %), seuil de décision de 0,5 :

| Modèle | ROC-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| Régression logistique | 0,842 | 0,783 | 0,504 | 0,614 | 0,738 |
| XGBoost | 0,840 | 0,770 | 0,522 | 0,622 | 0,752 |
| Random Forest | 0,823 | 0,634 | 0,547 | 0,587 | 0,764 |

- **Meilleur modèle** (selon le ROC-AUC) : régression logistique
- **Seuil au coût minimal** (avec des hypothèses de coûts d'exemple) : 0,2
- **Principaux facteurs de départ** (importance par permutation) : `tenure`, `InternetService`, `MonthlyCharges`

**Enseignements :**

- Les trois modèles ont des performances proches (ROC-AUC entre 0,82 et 0,84). Le modèle le plus simple, la régression logistique, obtient le meilleur ROC-AUC : un modèle plus complexe n'est pas forcément meilleur.
- Le Random Forest a la meilleure accuracy (0,764) mais le plus faible recall (0,634) : il rate davantage de clients qui partent. L'accuracy seule ne suffit donc pas pour choisir un modèle.
- Un seuil autour de 0,2 minimise le coût total avec les hypothèses d'exemple (500 par départ raté, 50 par contact) : un seuil bas est cohérent quand rater un départ coûte beaucoup plus cher qu'un contact inutile.

## 8. Bonnes pratiques appliquées

- Séparation entraînement / test stratifiée, jeu de test jamais utilisé pour entraîner
- Pipeline pour éviter la fuite de données et simplifier le déploiement
- Modèle de référence avant les modèles complexes
- Gestion explicite du déséquilibre des classes
- Métriques adaptées au problème, et pas seulement l'accuracy
- Reproductibilité avec une graine aléatoire fixée
- Interprétation du modèle reliée à des actions business
- Code organisé en étapes indépendantes, avec entrées et sorties claires

## 9. Limites

- Le modèle montre des **corrélations**, pas des causes : mesurer l'effet réel d'une offre demanderait un test A/B.
- Le meilleur modèle et le seuil sont choisis sur le jeu de test, ce qui rend les résultats légèrement optimistes. Une validation croisée ou un jeu de validation séparé serait plus rigoureux.
- Les hyperparamètres n'ont pas été optimisés finement.
- Les coûts utilisés pour choisir le seuil sont des hypothèses d'exemple.
- Les données viennent d'un seul opérateur : les performances peuvent se dégrader avec le temps et le modèle doit être réentraîné.
- Certaines variables (genre, senior) sont sensibles : dans un contexte réel, l'équité du modèle devrait être examinée.

## 10. Pistes d'amélioration

- Validation croisée pour des estimations plus fiables
- Optimisation des hyperparamètres (`GridSearchCV`, Optuna)
- Comparaison avec SMOTE pour le rééquilibrage
- Calibration des probabilités
- Déploiement de la démo en ligne et suivi du modèle dans le temps

## 11. Technologies

| Outil | Usage |
|---|---|
| Python | Langage |
| pandas, NumPy | Manipulation des données |
| scikit-learn | Pipeline, préparation, modèles, métriques, permutation importance |
| XGBoost | Modèle de gradient boosting |
| SHAP | Explication des prédictions |
| matplotlib | Graphiques |
| joblib | Sauvegarde du modèle |
| Streamlit | Démo web |

## 12. Auteur
Ghlissi Samar


