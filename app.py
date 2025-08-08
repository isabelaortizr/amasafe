from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# -------------------------
# Reglas (Plan A) para tipificar el riesgo
# -------------------------
UMB_FLOOD_PRECIP = 40.0    # mm/24h  (ajustable)
UMB_FLOOD_RIVER  = 5.0     # m       (ajustable)
UMB_DROUGHT_PRECIP = 5.0   # mm/24h  (ajustable)
UMB_DROUGHT_TEMP   = 32.0  # °C      (ajustable)
TIP_THRESHOLD = 0.8        # cuán fuerte debe ser la señal para tipificar

def classify_risk_type(precipitacion: float, temperatura: float, nivel_rio: float):
    """
    Devuelve ('flood' | 'drought' | 'none', scores_dict)
    Scores normalizados simples para hackathon (0..~1.5 aprox).
    """
    # Señal de inundación: lluvia alta y/o río alto
    flood_score = (
        0.6 * (precipitacion / max(UMB_FLOOD_PRECIP, 1.0)) +
        0.4 * (nivel_rio     / max(UMB_FLOOD_RIVER,  1.0))
    )

    # Señal de sequía: poca lluvia y alta temperatura
    drought_score = (
        0.6 * (max(0.0, temperatura - UMB_DROUGHT_TEMP) / 8.0) +
        0.4 * (max(0.0, UMB_DROUGHT_PRECIP - precipitacion) / max(UMB_DROUGHT_PRECIP, 1.0))
    )

    scores = {"flood": float(flood_score), "drought": float(drought_score), "none": 0.0}

    if flood_score < TIP_THRESHOLD and drought_score < TIP_THRESHOLD:
        kind = "none"
    else:
        kind = "flood" if flood_score >= drought_score else "drought"

    return kind, scores


# -------------------------
# Cargar modelo binario Riesgo (0/1)
# -------------------------
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)


@app.route('/')
def home():
    return 'API de predicción funcionando ✅'


@app.route('/predict', methods=['POST'])
def predict():
    print("📩 POST recibido en /predict")
    data = request.get_json(force=True, silent=True)
    print("📊 Datos:", data)

    if not data:
        return jsonify({'error': 'No se enviaron datos'}), 400

    try:
        precipitacion = float(data['precipitacion'])
        temperatura   = float(data['temperatura'])
        nivel_rio     = float(data['nivel_rio'])
    except (KeyError, TypeError, ValueError):
        return jsonify({'error': 'Faltan o son inválidos precipitacion/temperatura/nivel_rio'}), 400

    # --- Modelo binario ---
    X = np.array([precipitacion, temperatura, nivel_rio]).reshape(1, -1)
    riesgo_bin_model = int(model.predict(X)[0])

    prob = None
    if hasattr(model, "predict_proba"):
        try:
            prob = float(model.predict_proba(X)[0][1])
        except Exception:
            prob = None

    # --- Reglas tipo/score ---
    risk_type_rules, scores = classify_risk_type(precipitacion, temperatura, nivel_rio)
    max_score = max(scores["flood"], scores["drought"])

    # --- Fusión decisión (modelo OR reglas) ---
    riesgo_final = 1 if (riesgo_bin_model == 1 or max_score >= TIP_THRESHOLD) else 0

    # tipo final: si no hay señal fuerte y el modelo tampoco, 'none'
    if riesgo_final == 0:
        tipo_final = "none"
    else:
        # prioriza reglas (más explicable para la demo)
        tipo_final = "flood" if scores["flood"] >= scores["drought"] else "drought"

    return jsonify({
        "riesgo": riesgo_final,                    # 0/1 final
        "prob_riesgo": round(prob, 3) if prob is not None else None,
        "tipo": tipo_final,                        # 'flood' | 'drought' | 'none'
        "scores": scores,                          # para transparencia
        "detalles": {
            "modelo_riesgo_bin": riesgo_bin_model,
            "score_max": max_score,
            "decision_umbral": TIP_THRESHOLD
        }
    })

if __name__ == '__main__':
    # Cambia host/port si lo necesitas
    app.run(debug=True)
