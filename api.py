# api.py
from typing import List, Optional, Literal, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import joblib, json, os
from tensorflow.keras.models import load_model

# === Rutas de artefactos (mismo folder) ===
ENCODERS_IN = "encoders.pkl"
SCALER_IN = "scaler.pkl"
MODEL_IN = "modelo_estudiantes.h5"
THRESHOLD_IN = "threshold.json"

CAT_COLS = ["subject__name", "teacher__name"]
FEATURES = [
    "subject__name",
    "teacher__name",
    "avg_grade_previous",
    "passed_previous",
    "failed_previous",
    "num_previous_subjects",
]

# -------------------- Pydantic models --------------------
class HistItem(BaseModel):
    subject__name: Optional[str] = None
    teacher__name: Optional[str] = None
    number: float
    year: Optional[int] = None
    period: Optional[int] = None
    observations: Optional[str] = None

    # admitir variantes (subjectName/teacher)
    subjectName: Optional[str] = None
    teacher: Optional[str] = None

class CursoActual(BaseModel):
    subject__name: Optional[str] = None
    teacher__name: Optional[str] = None
    subjectName: Optional[str] = None
    teacher: Optional[str] = None

class Options(BaseModel):
    threshold_es: Literal["aprobacion", "dificultad"] = "aprobacion"
    holgura: float = 0.15
    min_alto: float = 0.85
    include_preventivo: bool = True
    base_preventivo: float = 0.25

class PredictRequest(BaseModel):
    historial: List[HistItem] = Field(..., description="Solo el historial del estudiante (materias cursadas)")
    materias_actuales: List[CursoActual] = Field(..., description="Materias actuales del estudiante")
    current_year: Optional[int] = None
    current_period: Optional[int] = None
    options: Optional[Options] = Options()

class PredictItem(BaseModel):
    subject__name: str
    teacher__name: str
    prob_dificultad: float
    necesita_apoyo: bool
    nivel: Literal["Alto", "Medio", "Bajo", "Preventivo"]

class PredictResponse(BaseModel):
    threshold_dificultad: float
    alto_threshold: float
    n_materias: int
    resultados: List[PredictItem]

# -------------------- Utilidades --------------------
def _normalize_text_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    return s.apply(lambda x: " ".join(x.split()))

def _encode_with_growth(series: pd.Series, le):
    series = series.astype(str)
    known = set(le.classes_)
    new = sorted(set(series) - known)
    if new:
        le.classes_ = np.concatenate([le.classes_, np.array(new, dtype=object)])
    return le.transform(series)

def _hist_to_df(items: List[HistItem]) -> pd.DataFrame:
    # mapear keys alternas
    rows = []
    for it in items:
        d = it.model_dump()
        subj = d.get("subject__name") or d.get("subjectName") or ""
        teach = d.get("teacher__name") or d.get("teacher") or ""
        rows.append(
            {
                "subject__name": subj,
                "teacher__name": teach,
                "number": d.get("number", 0),
                "year": d.get("year"),
                "period": d.get("period"),
                "observations": d.get("observations"),
            }
        )
    df = pd.DataFrame(rows)
    # normalizar
    df["subject__name"] = _normalize_text_series(df["subject__name"])
    df["teacher__name"] = _normalize_text_series(df["teacher__name"]).replace({"": "DESCONOCIDO"})
    df["number"] = pd.to_numeric(df["number"], errors="coerce").fillna(0.0)
    if "observations" not in df.columns:
        df["observations"] = None
    return df

def _actuales_to_df(items: List[CursoActual]) -> pd.DataFrame:
    rows = []
    for it in items:
        d = it.model_dump()
        subj = d.get("subject__name") or d.get("subjectName") or ""
        teach = d.get("teacher__name") or d.get("teacher") or ""
        rows.append({"subject__name": subj, "teacher__name": teach})
    df = pd.DataFrame(rows)
    df["subject__name"] = _normalize_text_series(df["subject__name"])
    df["teacher__name"] = _normalize_text_series(df["teacher__name"]).replace({"": "DESCONOCIDO"})
    return df

def _validar_historial(df_hist: pd.DataFrame):
    if df_hist is None or df_hist.empty:
        raise HTTPException(status_code=400, detail="El historial está vacío. Debes enviar materias cursadas.")
    if "number" not in df_hist.columns:
        raise HTTPException(status_code=400, detail="El historial debe incluir la columna 'number'.")

def _ensure_target_aprobacion(df_hist: pd.DataFrame) -> pd.DataFrame:
    """
    Target para agregados: 1=APROBADO (coincide con tu dataset de entrenamiento).
    Usa observations (RO/RE) y nota <70 para marcar no aprobado.
    """
    df = df_hist.copy()
    obs = df["observations"].astype(str).str.upper().str.strip()
    nota = pd.to_numeric(df["number"], errors="coerce").fillna(0)
    # reprobado/retirado o nota < 70 => 0
    aprobado = (~obs.isin({"RO", "RE"})) & (nota >= 70)
    df["target"] = aprobado.astype(int)
    return df

def _agregados_historial(df_hist: pd.DataFrame):
    df = _ensure_target_aprobacion(df_hist)
    avg = float(df["number"].mean()) if len(df) else 0.0
    passed = int(df["target"].sum())
    nprev = int(len(df))
    failed = int(nprev - passed)
    return avg, passed, failed, nprev

# -------------------- App y artefactos --------------------
app = FastAPI(title="Modelo de Dificultad por Estudiante", version="1.0.0")

# --- CORS: dev sin errores, prod configurable por ENV ---
# Si ALLOWED_ORIGINS="*" -> abre todo (sin credenciales). Ej: http://localhost:3000, etc.
# Si defines ALLOWED_ORIGINS="https://tu-front.com,https://otro.com" -> restringe orígenes y permite credenciales.
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*").strip()
if allowed_origins_env == "*":
    _origins = ["*"]
    _allow_credentials = False  # con "*" no se deben enviar credenciales
else:
    _origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
    _allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
    # expose_headers=["*"],  # descomenta si necesitas leer headers desde el front
    max_age=86400,
)
# --- Fin CORS ---

class _State:
    encoders: Any = None
    scaler: Any = None
    model: Any = None
    threshold_file: float = 0.5  # como fue guardado (prob. de aprobación por defecto)

STATE = _State()

@app.on_event("startup")
def _load_artifacts():
    STATE.encoders = joblib.load(ENCODERS_IN)
    STATE.scaler = joblib.load(SCALER_IN)
    STATE.model = load_model(MODEL_IN)
    try:
        with open(THRESHOLD_IN, "r", encoding="utf-8") as f:
            STATE.threshold_file = float(json.load(f)["threshold"])
    except Exception:
        STATE.threshold_file = 0.5

@app.get("/health")
def health():
    return {"status": "ok"}

# -------------------- Endpoint principal --------------------
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    df_hist = _hist_to_df(req.historial)

    # Filtro temporal opcional (para evitar fuga del período actual)
    if req.current_year is not None and req.current_period is not None:
        if {"year", "period"}.issubset(df_hist.columns):
            df_hist = df_hist[
                (df_hist["year"] < req.current_year)
                | ((df_hist["year"] == req.current_year) & (df_hist["period"] < req.current_period))
            ]

    _validar_historial(df_hist)
    avg_prev, pass_prev, fail_prev, n_prev = _agregados_historial(df_hist)

    df_act = _actuales_to_df(req.materias_actuales)
    if df_act.empty:
        raise HTTPException(status_code=400, detail="Debes enviar al menos una materia actual.")

    # Armar features
    df_features = df_act.assign(
        avg_grade_previous=avg_prev,
        passed_previous=pass_prev,
        failed_previous=fail_prev,
        num_previous_subjects=n_prev,
    )[FEATURES]

    # Codificar categóricas con crecimiento (tolerar nuevas clases)
    for c in CAT_COLS:
        df_features[c] = _encode_with_growth(df_features[c], STATE.encoders[c])

    # Escalar
    X_scaled = STATE.scaler.transform(df_features[FEATURES])

    # El modelo actual devuelve PROB. DE APROBACIÓN -> convertir a dificultad
    proba_aprob = STATE.model.predict(X_scaled, verbose=0).ravel()
    proba_dif = 1.0 - proba_aprob

    # Elegir umbral para dificultad
    opts = req.options or Options()
    if opts.threshold_es == "aprobacion":
        thr_diff = 1.0 - STATE.threshold_file
    else:
        thr_diff = STATE.threshold_file

    # Holgura para "Alto"
    alto_thr = min(0.99, max(thr_diff + opts.holgura, opts.min_alto))

    # construir salida
    out = df_act.copy()
    out["prob_dificultad"] = proba_dif
    out["necesita_apoyo"] = out["prob_dificultad"] >= thr_diff

    # Nivel (con preventivo opcional)
    if opts.include_preventivo:
        preventivo_mask = (out["prob_dificultad"] >= opts.base_preventivo) & (out["prob_dificultad"] < thr_diff)
    else:
        preventivo_mask = pd.Series([False] * len(out), index=out.index)

    condiciones = [
        out["prob_dificultad"] >= alto_thr,  # Alto
        (out["prob_dificultad"] >= thr_diff) & (out["prob_dificultad"] < alto_thr),  # Medio
        preventivo_mask,  # Preventivo
    ]
    niveles = ["Alto", "Medio", "Preventivo"]
    out["nivel"] = np.select(condiciones, niveles, default="Bajo")

    out["prob_dificultad"] = out["prob_dificultad"].round(3)
    out = out.sort_values("prob_dificultad", ascending=False).reset_index(drop=True)

    resultados = [
        PredictItem(
            subject__name=row["subject__name"],
            teacher__name=row["teacher__name"],
            prob_dificultad=float(row["prob_dificultad"]),
            necesita_apoyo=bool(row["necesita_apoyo"]),
            nivel=row["nivel"],
        )
        for _, row in out.iterrows()
    ]

    return PredictResponse(
        threshold_dificultad=float(thr_diff),
        alto_threshold=float(alto_thr),
        n_materias=len(resultados),
        resultados=resultados,
    )

# (opcional) ejecutar directo: uvicorn api:app --reload --port 8000
