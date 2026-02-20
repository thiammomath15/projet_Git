import os
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

# Créer dossier models
os.makedirs("models", exist_ok=True)

# Charger données exemple
X, y = load_iris(return_X_y=True)

# Entraîner modèle
model = LogisticRegression()
model.fit(X, y)

# Sauvegarder modèle
with open("models/modele.pkl", "wb") as f:
    pickle.dump(model, f)

print("Modèle sauvegardé avec succès !")