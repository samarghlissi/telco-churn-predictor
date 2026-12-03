"""ETAPE 7 : quels facteurs poussent les clients a partir ?"""
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

DOSSIER = Path(__file__).parent
test = pd.read_csv(DOSSIER / "donnees" / "test.csv")
X_test, y_test = test.drop(columns="Churn"), test["Churn"]
modeles = joblib.load(DOSSIER / "resultats" / "modeles.joblib")
meilleur = pd.read_csv(DOSSIER / "resultats" / "resultats_modeles.csv")["Modele"][0]

# Methode 1 : on melange une colonne au hasard. Plus le modele devient mauvais,
# plus cette colonne est importante.
r = permutation_importance(modeles[meilleur], X_test, y_test,
                           scoring="roc_auc", n_repeats=5, random_state=42)
importance = pd.Series(r.importances_mean, index=X_test.columns).sort_values(ascending=False)
print(importance.head(8).round(4))
print("\nLes 3 facteurs principaux :", ", ".join(importance.index[:3]))

importance.to_csv(DOSSIER / "resultats" / "importance_variables.csv", header=["importance"])
importance.head(10).iloc[::-1].plot(kind="barh", title="Variables les plus importantes")
plt.tight_layout()
plt.savefig(DOSSIER / "resultats" / "04_importance_variables.png")
plt.close()

# Methode 2 : SHAP montre aussi la direction (pousse vers le depart ou vers le maintien)
try:
    import shap
    pipe = modeles["XGBoost"]
    prep = pipe.named_steps["prep"]
    X_t = pd.DataFrame(prep.transform(X_test), columns=prep.get_feature_names_out())
    valeurs = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(X_t)
    shap.summary_plot(valeurs, X_t, max_display=12, show=False)
    plt.savefig(DOSSIER / "resultats" / "05_shap.png", bbox_inches="tight")
    print("Graphique SHAP enregistre.")
except Exception as erreur:
    print("SHAP indisponible :", erreur)
