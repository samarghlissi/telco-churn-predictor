"""ETAPE 4 : modeles de reference (la barre a depasser)"""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DOSSIER = Path(__file__).parent
train = pd.read_csv(DOSSIER / "donnees" / "train.csv")
test = pd.read_csv(DOSSIER / "donnees" / "test.csv")
X_train, y_train = train.drop(columns="Churn"), train["Churn"]
X_test, y_test = test.drop(columns="Churn"), test["Churn"]

# Preparation : nombres -> meme echelle ; textes -> colonnes 0/1
colonnes_num = ["tenure", "MonthlyCharges", "TotalCharges"]
colonnes_cat = [c for c in X_train.columns if c not in colonnes_num]
def preparation():
    return ColumnTransformer([
        ("num", StandardScaler(), colonnes_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), colonnes_cat)])

modeles = {
    "Modele idiot (repond toujours : il reste)": DummyClassifier(strategy="most_frequent"),
    "Regression logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
}
for nom, modele in modeles.items():
    pipe = Pipeline([("prep", preparation()), ("model", modele)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(nom)
    print("   Accuracy :", round(accuracy_score(y_test, pred), 3),
          "| Recall :", round(recall_score(y_test, pred), 3))

print("\nLe modele idiot a une bonne accuracy mais un recall de 0 : il ne detecte aucun depart !")
