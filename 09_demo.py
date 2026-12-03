"""ETAPE 9 : demo web. Clic droit -> Run : la page s'ouvre dans le navigateur."""
import sys
from pathlib import Path
import joblib
import pandas as pd

# Si on lance avec le bouton Run, on relance le fichier avec Streamlit
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    hors_streamlit = get_script_run_ctx(suppress_warning=True) is None
except Exception:
    hors_streamlit = False
if __name__ == "__main__" and hors_streamlit:
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", __file__, "--browser.gatherUsageStats", "false"]
    sys.exit(cli.main())

import streamlit as st

st.title("Prediction du depart d'un client")
modele = joblib.load(Path(__file__).parent / "resultats" / "churn_model.joblib")

oui_non = ["Yes", "No"]
service = ["No", "Yes", "No internet service"]
choix = {
    "gender": ["Female", "Male"], "SeniorCitizen": [0, 1], "Partner": oui_non,
    "Dependents": oui_non, "PhoneService": oui_non,
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": service, "OnlineBackup": service, "DeviceProtection": service,
    "TechSupport": service, "StreamingTV": service, "StreamingMovies": service,
    "Contract": ["Month-to-month", "One year", "Two year"], "PaperlessBilling": oui_non,
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
}

# Un menu par colonne, sur 2 colonnes d'affichage
client = {}
colonnes = st.columns(2)
for i, (nom, options) in enumerate(choix.items()):
    client[nom] = colonnes[i % 2].selectbox(nom, options)
client["tenure"] = st.slider("tenure (anciennete en mois)", 0, 72, 12)
client["MonthlyCharges"] = st.number_input("MonthlyCharges (facture mensuelle)", 0.0, 200.0, 70.0)
client["TotalCharges"] = client["tenure"] * client["MonthlyCharges"]

if st.button("Predire"):
    proba = modele.predict_proba(pd.DataFrame([client]))[0, 1]
    st.metric("Probabilite de depart", f"{proba:.1%}")
