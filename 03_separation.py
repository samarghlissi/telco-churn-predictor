"""ETAPE 3 : separer 80 % entrainement / 20 % test"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DOSSIER = Path(__file__).parent
df = pd.read_csv(DOSSIER / "donnees" / "data_propre.csv")

# stratify = meme proportion de clients partis dans les deux parties
train, test = train_test_split(df, test_size=0.2, stratify=df["Churn"], random_state=42)

train.to_csv(DOSSIER / "donnees" / "train.csv", index=False)
test.to_csv(DOSSIER / "donnees" / "test.csv", index=False)
print("Entrainement :", len(train), "clients | Test :", len(test), "clients")
