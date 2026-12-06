"""ETAPE 2 : nettoyer les donnees"""
from pathlib import Path
import pandas as pd

DOSSIER = Path(__file__).parent
(DOSSIER / "donnees").mkdir(exist_ok=True)

df = pd.read_csv(DOSSIER / "WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 1. TotalCharges est du texte (cases vides pour les clients tout neufs) -> nombre, vide = 0
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

# 2. customerID ne sert a rien pour predire
df = df.drop(columns="customerID")

# 3. Churn en nombre : 1 = parti, 0 = reste
df["Churn"] = (df["Churn"] == "Yes").astype(int)

df.to_csv(DOSSIER / "donnees" / "data_propre.csv", index=False)
print("Donnees nettoyees :", df.shape)
