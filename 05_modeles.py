"""ETAPE 5 : entrainer et comparer 3 modeles"""
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DOSSIER = Path(__file__).parent
(DOSSIER / "resultats").mkdir(exist_ok=True)
train = pd.read_csv(DOSSIER / "donnees" / "train.csv")
test = pd.read_csv(DOSSIER / "donnees" / "test.csv")
X_train, y_train = train.drop(columns="Churn"), train["Churn"]
X_test, y_test = test.drop(columns="Churn"), test["Churn"]

colonnes_num = ["tenure", "MonthlyCharges", "TotalCharges"]
colonnes_cat = [c for c in X_train.columns if c not in colonnes_num]
preparation = ColumnTransformer([
    ("num", StandardScaler(), colonnes_num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), colonnes_cat)])

# class_weight / scale_pos_weight : les clients partis (rares) comptent davantage
ratio = (y_train == 0).sum() / (y_train == 1).sum()
modeles = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                             scale_pos_weight=ratio, random_state=42),
}

entraines, lignes = {}, []
for nom, modele in modeles.items():
    pipe = Pipeline([("prep", clone(preparation)), ("model", modele)])
    pipe.fit(X_train, y_train)
    entraines[nom] = pipe
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = pipe.predict(X_test)
    lignes.append({"Modele": nom,
                   "ROC-AUC": roc_auc_score(y_test, proba),
                   "Recall": recall_score(y_test, pred),
                   "Precision": precision_score(y_test, pred),
                   "F1": f1_score(y_test, pred),
                   "Accuracy": accuracy_score(y_test, pred)})

# Tableau trie : le meilleur modele (ROC-AUC) est en premier
resultats = pd.DataFrame(lignes).sort_values("ROC-AUC", ascending=False)
print(resultats.round(3).to_string(index=False))
meilleur = resultats["Modele"].iloc[0]
print("\nMeilleur modele :", meilleur)

resultats.round(4).to_csv(DOSSIER / "resultats" / "resultats_modeles.csv", index=False)
joblib.dump(entraines, DOSSIER / "resultats" / "modeles.joblib")

# Graphique : matrice de confusion du meilleur modele + courbes ROC
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ConfusionMatrixDisplay.from_estimator(entraines[meilleur], X_test, y_test, ax=axes[0], colorbar=False)
for nom, pipe in entraines.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=nom, ax=axes[1])
plt.savefig(DOSSIER / "resultats" / "02_evaluation.png")
