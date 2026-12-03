"""ETAPE 1 : explorer les donnees (qui part le plus ?)"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DOSSIER = Path(__file__).parent
(DOSSIER / "resultats").mkdir(exist_ok=True)

df = pd.read_csv(DOSSIER / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Lignes et colonnes :", df.shape)

# 1 = client parti, 0 = client reste
df["parti"] = (df["Churn"] == "Yes").astype(int)
print("Taux de churn :", round(df["parti"].mean() * 100, 1), "%")

# Taux de depart selon le contrat, l'anciennete et la facture
par_contrat = df.groupby("Contract")["parti"].mean()
tranches = pd.cut(df["tenure"], [-1, 6, 12, 24, 48, 72])
par_anciennete = df.groupby(tranches)["parti"].mean()
par_facture = df.groupby(pd.qcut(df["MonthlyCharges"], 4))["parti"].mean()
print(par_contrat.round(3), par_anciennete.round(3), par_facture.round(3), sep="\n\n")

# Un graphique avec les 3 resultats
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, serie, titre in zip(axes, [par_contrat, par_anciennete, par_facture],
                            ["Contrat", "Anciennete (mois)", "Facture mensuelle"]):
    serie.plot(kind="bar", ax=ax, title="Churn selon : " + titre)
plt.tight_layout()
plt.savefig(DOSSIER / "resultats" / "01_exploration.png")
print("Graphique enregistre dans resultats/")
