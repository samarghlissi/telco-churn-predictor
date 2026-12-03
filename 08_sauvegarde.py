"""ETAPE 8 : sauvegarder le meilleur modele (pour la demo)"""
from pathlib import Path
import joblib
import pandas as pd

DOSSIER = Path(__file__).parent
modeles = joblib.load(DOSSIER / "resultats" / "modeles.joblib")
resultats = pd.read_csv(DOSSIER / "resultats" / "resultats_modeles.csv")

meilleur = resultats["Modele"][0]
joblib.dump(modeles[meilleur], DOSSIER / "resultats" / "churn_model.joblib")

print(resultats.round(3).to_string(index=False))
print("\nMeilleur modele sauvegarde :", meilleur)
