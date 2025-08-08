# model/risk_typing.py
import numpy as np

def classify_risk_type(precipitacion, temperatura, nivel_rio):
    """
    Devuelve ('flood' | 'drought' | 'none', scores_dict)
    Reglas simples con umbrales ajustables para demo.
    """
    # --- Umbrales demo (ajusta para tu pitch) ---
    UMB_FLOOD_PRECIP = 40.0     # mm en 24h
    UMB_FLOOD_RIVER  = 5.0      # m
    UMB_DROUGHT_PRECIP = 5.0    # mm en 24h
    UMB_DROUGHT_TEMP   = 32.0   # °C

    # Scores lineales (mezclan señales)
    flood_score   = 0.6 * (precipitacion / max(UMB_FLOOD_PRECIP, 1)) + 0.4 * (nivel_rio / max(UMB_FLOOD_RIVER, 1))
    drought_score = 0.6 * (max(0, temperatura - UMB_DROUGHT_TEMP) / 8.0) + 0.4 * (max(0, UMB_DROUGHT_PRECIP - precipitacion) / UMB_DROUGHT_PRECIP)

    scores = {"flood": float(flood_score), "drought": float(drought_score), "none": 0.0}

    if flood_score < 0.8 and drought_score < 0.8:
      # nada contundente
      kind = "none"
    else:
      kind = "flood" if flood_score >= drought_score else "drought"

    return kind, scores
