"""ETAPE 6 : choisir le seuil de decision (a partir de quelle probabilite on contacte un client)"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

COUT_CLIENT_PERDU = 500   # hypothese d'exemple : un depart non detecte coute 500
COUT_CONTACT = 50         # hypothese d'exemple : contacter un client coute 50

DOSSIER = Path(__file__).parent
test = pd.read_csv(DOSSIER / "donnees" / "test.csv")
X_test, y_test = test.drop(columns="Churn"), test["Churn"]
modeles = joblib.load(DOSSIER / "resultats" / "modeles.joblib")
meilleur = pd.read_csv(DOSSIER / "resultats" / "resultats_modeles.csv")["Modele"][0]
proba = modeles[meilleur].predict_proba(X_test)[:, 1]

# On teste plusieurs seuils et on calcule le cout total de chacun
lignes = []
for seuil in np.arange(0.10, 0.91, 0.05):
    pred = (proba >= seuil).astype(int)
    vrai_neg, faux_pos, faux_neg, vrai_pos = confusion_matrix(y_test, pred).ravel()
    cout = faux_neg * COUT_CLIENT_PERDU + (vrai_pos + faux_pos) * COUT_CONTACT
    lignes.append({"Seuil": round(seuil, 2),
                   "Recall": round(vrai_pos / (vrai_pos + faux_neg), 3),
                   "Clients_contactes": vrai_pos + faux_pos,
                   "Cout_total": cout})
seuils = pd.DataFrame(lignes)
print(seuils.to_string(index=False))

meilleur_seuil = seuils.loc[seuils["Cout_total"].idxmin(), "Seuil"]
print("\nSeuil au cout minimal (hypotheses d'exemple) :", meilleur_seuil)

seuils.to_csv(DOSSIER / "resultats" / "seuils_cout.csv", index=False)
json.dump({"meilleur_seuil": float(meilleur_seuil)}, open(DOSSIER / "resultats" / "seuil.json", "w"))
seuils.plot(x="Seuil", y="Cout_total", title="Cout total selon le seuil")
plt.savefig(DOSSIER / "resultats" / "03_seuil_cout.png")
