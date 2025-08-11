# entrenar_modelo.py
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, fbeta_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

CSV_IN = "dataset_estudiantes.csv"
ENCODERS_OUT = "encoders.pkl"
SCALER_OUT = "scaler.pkl"
MODEL_OUT = "modelo_estudiantes.h5"
THRESHOLD_OUT = "threshold.json"

CAT_COLS = ["subject__name", "teacher__name"]
FEATURES = ["subject__name", "teacher__name",
            "avg_grade_previous", "passed_previous",
            "failed_previous", "num_previous_subjects"]

BETA = 0.5  # <— prioriza precisión. Usa 1.0 para F1 o 2.0 si prefieres recall alto.

def metrics_at_threshold(y_true, y_proba, t):
    y_pred = (y_proba >= t).astype(int)
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fbeta = fbeta_score(y_true, y_pred, beta=BETA, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    return p, r, f1, fbeta, acc

def main():
    df = pd.read_csv(CSV_IN)

    # Encoders
    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    joblib.dump(encoders, ENCODERS_OUT)

    X = df[FEATURES].copy()
    y = df["target"].astype(int).values

    # Escalado
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, SCALER_OUT)

    # Split estratificado
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # class_weight por si hay desbalance
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}

    # Modelo
    model = Sequential([
        Dense(32, activation="relu", input_shape=(X_train.shape[1],)),
        Dense(16, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(X_train, y_train,
              validation_data=(X_val, y_val),
              epochs=50,
              callbacks=[early_stop],
              verbose=1,
              class_weight=class_weight)

    # Eval + selección de umbral
    y_val_proba = model.predict(X_val, verbose=0).ravel()
    ts = np.linspace(0.05, 0.95, 91)  # barrido de umbrales
    scores = []
    for t in ts:
        p, r, f1, fbeta, acc = metrics_at_threshold(y_val, y_val_proba, t)
        scores.append((t, p, r, f1, fbeta, acc))

    # Elige el umbral que maximiza F_beta (más precisión con BETA=0.5)
    best = max(scores, key=lambda x: x[4])
    t_star, p, r, f1, fbeta, acc = best

    print(f"🔎 Mejor umbral (F{BETA}): {t_star:.3f}")
    print(f"   precision={p:.3f} recall={r:.3f} f1={f1:.3f} acc={acc:.3f}")

    # Guardar
    model.save(MODEL_OUT)
    with open(THRESHOLD_OUT, "w", encoding="utf-8") as f:
        json.dump({"threshold": float(t_star), "beta": BETA}, f)

    print(f"✅ Modelo: {MODEL_OUT}")
    print(f"🧩 Artefactos: {ENCODERS_OUT}, {SCALER_OUT}")
    print(f"📝 Umbral guardado en: {THRESHOLD_OUT}")

if __name__ == "__main__":
    main()
