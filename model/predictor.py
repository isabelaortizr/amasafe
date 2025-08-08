# model/predictor.py

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Cargar dataset
df = pd.read_csv('data/historial.csv')

# Variables independientes y objetivo
X = df[['precipitacion', 'temperatura', 'nivel_rio']]
y = df['evento']

# Entrenar modelo
clf = RandomForestClassifier(n_estimators=100)
clf.fit(X, y)

# Guardar modelo entrenado
with open('model/model.pkl', 'wb') as f:
    pickle.dump(clf, f)

print("✅ Modelo entrenado y guardado en model/model.pkl")
