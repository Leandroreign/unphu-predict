# predecir_por_estudiante.py
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
import json

# ==== Artefactos entrenados ====
THRESHOLD_IN = "threshold.json"
ENCODERS_IN  = "encoders.pkl"
SCALER_IN    = "scaler.pkl"
MODEL_IN     = "modelo_estudiantes.h5"

CAT_COLS = ["subject__name", "teacher__name"]
FEATURES = ["subject__name", "teacher__name",
            "avg_grade_previous", "passed_previous",
            "failed_previous", "num_previous_subjects"]

# ------------------ Utilidades ------------------
def cargar_artefactos():
    encoders = joblib.load(ENCODERS_IN)
    scaler   = joblib.load(SCALER_IN)
    model    = load_model(MODEL_IN)
    try:
        with open(THRESHOLD_IN, "r", encoding="utf-8") as f:
            threshold = json.load(f)["threshold"]
    except Exception:
        threshold = 0.5  # fallback
    return encoders, scaler, model, threshold

def _encode_with_growth(series: pd.Series, le):
    """LabelEncoder tolerante: agrega nuevas clases sin romper las existentes."""
    series = series.astype(str)
    known = set(le.classes_)
    new = sorted(set(series) - known)
    if new:
        le.classes_ = np.concatenate([le.classes_, np.array(new, dtype=object)])
    return le.transform(series)

def _asegura_target(df_hist_est: pd.DataFrame) -> pd.DataFrame:
    """Si el historial no trae 'target', lo define como (number>=70)."""
    df = df_hist_est.copy()
    if "target" not in df.columns:
        df["target"] = (pd.to_numeric(df["number"], errors="coerce").fillna(0) >= 70).astype(int)
    return df

def _validar_historial(df_hist_est: pd.DataFrame):
    req = {"number"}
    faltan = req - set(df_hist_est.columns)
    if faltan:
        raise ValueError(f"El historial del estudiante debe incluir columnas {sorted(list(req))}. Faltan: {sorted(list(faltan))}")
    if len(df_hist_est) == 0:
        raise ValueError("El historial del estudiante está vacío. No se puede predecir sin historial.")

def agregados_historial(df_hist_est: pd.DataFrame):
    """Agregados SOLO del historial pasado de ese estudiante (sin inventar)."""
    _validar_historial(df_hist_est)
    df = _asegura_target(df_hist_est)
    df = df.copy()
    df["number"] = pd.to_numeric(df["number"], errors="coerce").fillna(0)

    avg_grade_previous    = float(df["number"].mean()) if len(df) else 0.0
    passed_previous       = int(df["target"].sum()) if "target" in df.columns else 0
    num_previous_subjects = int(len(df))
    failed_previous       = int(num_previous_subjects - passed_previous)
    return avg_grade_previous, passed_previous, failed_previous, num_previous_subjects

def armar_df_actual_desde_historial(materias_actuales: pd.DataFrame,
                                    df_hist_est: pd.DataFrame,
                                    current_year: int | None = None,
                                    current_period: int | None = None) -> pd.DataFrame:
    """
    materias_actuales: DataFrame con columnas: subject__name, teacher__name (actuales)
    df_hist_est: SOLO historial pasado del mismo estudiante (sus materias ya cursadas).
                 Opcionalmente puede traer year/period; si pasas current_year/period se filtra para evitar fuga temporal.
    """
    hist = df_hist_est.copy()

    # Filtro temporal opcional (si pasas año/período actual)
    if current_year is not None and current_period is not None and {"year","period"}.issubset(hist.columns):
        hist = hist[
            (hist["year"] < current_year) |
            ((hist["year"] == current_year) & (hist["period"] < current_period))
        ]

    # Si después del filtro no queda nada, se considera sin historial
    _validar_historial(hist)

    avg_prev, pass_prev, fail_prev, n_prev = agregados_historial(hist)

    df_current = materias_actuales.copy()
    for c in ["subject__name","teacher__name"]:
        if c not in df_current.columns:
            raise ValueError(f"materias_actuales debe incluir la columna '{c}'")
    df_current["subject__name"] = df_current["subject__name"].astype(str).str.strip()
    df_current["teacher__name"] = df_current["teacher__name"].astype(str).str.strip().replace({"": "DESCONOCIDO"})

    df_current = df_current.assign(
        avg_grade_previous=avg_prev,
        passed_previous=pass_prev,
        failed_previous=fail_prev,
        num_previous_subjects=n_prev
    )
    return df_current[FEATURES]

def predecir_riesgo(df_current_features: pd.DataFrame,
                    encoders, scaler, model,
                    threshold: float,
                    holgura: float = 0.15,
                    min_alto: float = 0.85,
                    threshold_es: str = "aprobacion"  # "aprobacion" o "dificultad"
                    ) -> pd.DataFrame:
    """
    Si tu threshold.json fue calculado con probabilidad de APROBACIÓN (lo usual en tu flujo),
    usa threshold_es="aprobacion" para convertirlo al umbral de DIFICULTAD.
    Si ya lo recalibraste para DIFICULTAD, pon threshold_es="dificultad".
    """
    df = df_current_features.copy()

    # Codificar categóricas
    for col in ["subject__name", "teacher__name"]:
        df[col] = _encode_with_growth(df[col], encoders[col])

    # Escalar y predecir (el modelo actual predice APROBACIÓN)
    X_scaled = scaler.transform(df[["subject__name","teacher__name",
                                    "avg_grade_previous","passed_previous",
                                    "failed_previous","num_previous_subjects"]])
    proba_aprob = model.predict(X_scaled, verbose=0).ravel()

    # ---- convertir a DIFICULTAD ----
    proba_dif = 1.0 - proba_aprob

    # convertir el UMBRAL a dificultad si venía de aprobación
    thr = (1.0 - threshold) if threshold_es == "aprobacion" else threshold

    # holgura para que "Alto" sea bien exigente
    alto_threshold = min(0.99, max(thr + holgura, min_alto))

    out = df_current_features[["subject__name","teacher__name"]].copy()
    out["prob_dificultad"] = proba_dif
    out["necesita_apoyo"] = out["prob_dificultad"] >= thr

    # niveles con holgura
    condiciones = [
        out["prob_dificultad"] >= alto_threshold,                         # Alto
        (out["prob_dificultad"] >= thr) & (out["prob_dificultad"] < alto_threshold),  # Medio
        out["prob_dificultad"] < thr                                      # Bajo
    ]
    niveles = ["Alto", "Medio", "Bajo"]
    out["nivel"] = np.select(condiciones, niveles, default="Bajo")

    out["prob_dificultad"] = out["prob_dificultad"].round(3)
    out = out.sort_values("prob_dificultad", ascending=False).reset_index(drop=True)
    return out



# ------------------ Ejemplo de uso ------------------
if __name__ == "__main__":
    # 1) Carga tus artefactos entrenados
    encoders, scaler, model, threshold = cargar_artefactos()
    print(f"Umbral usado: {threshold:.3f}")

    # 2) Pasa el HISTORIAL del estudiante (solo materias ya cursadas por él/ella)
    #    Debe traer al menos 'number'; si no trae 'target', se calcula como number>=70.
    #    (Opcional) year/period, si quieres filtrar con current_year/current_period.
    df_hist_est = pd.DataFrame([{'subject__name': 'MATEMATICA DISCRETA II', 'teacher__name': 'GENARO RODRIGUEZ', 'number': 92, 'year': 2023, 'period': 1}, {'subject__name': 'FÍSICA GENERAL II', 'teacher__name': 'FRANK REINALDO MONTERO', 'number': 100, 'year': 2023, 'period': 2}, {'subject__name': 'TELEPROCESO I', 'teacher__name': 'EDISON RODRIGUEZ', 'number': 93, 'year': 2023, 'period': 2}, {'subject__name': 'ANÁLISIS Y DISEÑO DE SISTEMAS I', 'teacher__name': 'NADIA MARIA DISLA', 'number': 91, 'year': 2023, 'period': 2}, {'subject__name': 'LENGUAJES DE PROGRAMACIÓN I', 'teacher__name': 'JOSE RAMON ROMERO', 'number': 98, 'year': 2023, 'period': 2}, {'subject__name': 'INGLÉS TÉCNICO II', 'teacher__name': 'PRISCILLA PEREZ', 'number': 83, 'year': 2023, 'period': 2}, {'subject__name': 'ECUACIONES DIFERENCIALES', 'teacher__name': 'MERCY YNMACULADA CASTILLO', 'number': 0, 'year': 2023, 'period': 2}, {'subject__name': 'INTRODUCCIÓN A LA ECONOMÍA', 'teacher__name': 'FELIX RAMÓN PEGUERO', 'number': 82, 'year': 2023, 'period': 3}, {'subject__name': 'ANÁLISIS Y DISEÑO DE SISTEMAS II', 'teacher__name': 'LEONEL FEDERICO SAVERY GALARZA', 'number': 95, 'year': 2023, 'period': 3}, {'subject__name': 'BASE DE DATOS I', 'teacher__name': 'YAHINA PATRICIA MEJIA', 'number': 86, 'year': 2023, 'period': 3}, {'subject__name': 'SISTEMAS OPERATIVOS PARA COMPUTADORAS', 'teacher__name': 'HUGO JOSE PARADA', 'number': 92, 'year': 2023, 'period': 3}, {'subject__name': 'LENGUAJES DE PROGRAMACIÓN II', 'teacher__name': 'JOSE RAMON ROMERO', 'number': 0, 'year': 2023, 'period': 3}, {'subject__name': 'ORGANIZACIÓN Y ARQUITECTURA DEL COMPUTADOR', 'teacher__name': 'CESAR ALEXANDER MOYA', 'number': 85, 'year': 2023, 'period': 3}, {'subject__name': 'MÉTODOS ESTADÍSTICOS', 'teacher__name': 'ANTONIO MESA', 'number': 73, 'year': 2023, 'period': 3}, {'subject__name': 'CONTABILIDAD GENERAL I', 'teacher__name': 'ANA YANKELY ABREU', 'number': 90, 'year': 2024, 'period': 1}, {'subject__name': 'FÍSICA GENERAL III', 'teacher__name': 'GUSTAVO ADOLFO REGALADO', 'number': 0, 'year': 2024, 'period': 1}, {'subject__name': 'LABORATORIO DE FÍSICA GENERAL I', 'teacher__name': 'JULIO PAVLUSHA BAUTISTA', 'number': 95, 'year': 2024, 'period': 1}, {'subject__name': 'TELEPROCESO II', 'teacher__name': 'RAUL MEJIA', 'number': 90, 'year': 2024, 'period': 1}, {'subject__name': 'BASE DE DATOS II', 'teacher__name': 'YAHINA PATRICIA MEJIA', 'number': 90, 'year': 2024, 'period': 1}, {'subject__name': 'ÉTICA PROFESIONAL', 'teacher__name': 'LUCIA VASQUEZ ESPINOLA', 'number': 90, 'year': 2024, 'period': 1}, {'subject__name': 'MÉTODOS NUMÉRICOS Y PROGRAMACIÓN', 'teacher__name': 'YOBANKA SANTA CLETO', 'number': 0, 'year': 2024, 'period': 1}, {'subject__name': 'FÍSICA GENERAL III', 'teacher__name': 'ALAN IGOR JORGE', 'number': 80, 'year': 2024, 'period': 2}, {'subject__name': 'LABORATORIO DE FÍSICA GENERAL II', 'teacher__name': 'JHOEL PEGUERO', 'number': 92, 'year': 2024, 'period': 2}, {'subject__name': 'LENGUAJE DE PROGRAMACIÓN C', 'teacher__name': 'AMBIORIX LIRIANO', 'number': 91, 'year': 2024, 'period': 2}, {'subject__name': 'LENGUAJES DE PROGRAMACIÓN II', 'teacher__name': 'SANTIAGO RAMIREZ', 'number': 100, 'year': 2024, 'period': 2}, {'subject__name': 'ECUACIONES DIFERENCIALES', 'teacher__name': 'GENARO RODRIGUEZ', 'number': 85, 'year': 2024, 'period': 2}, {'subject__name': 'PROYECTO INTEGRADOR DE CONOCIMIENTOS I', 'teacher__name': 'MARIO VINICIO MESA', 'number': 85, 'year': 2024, 'period': 2}, {'subject__name': 'ADM. DEL PROCESAMIENTO ELECTRÓNICO DE DATOS', 'teacher__name': 'JOSE ANIBAL TOLENTINO SUSANA', 'number': 93, 'year': 2024, 'period': 3}, {'subject__name': 'INTRODUCCIÓN AL LENGUAJE ASSEMBLER', 'teacher__name': 'SANTIAGO RAMIREZ', 'number': 96, 'year': 2024, 'period': 3}, {'subject__name': 'DISEÑO E INSTALACIÓN DE REDES', 'teacher__name': 'EDISON RODRIGUEZ', 'number': 80, 'year': 2024, 'period': 3}, {'subject__name': 'INVESTIGACIÓN DE OPERACIONES I', 'teacher__name': 'ELISEO ANTONIO CABRERA', 'number': 90, 'year': 2024, 'period': 3}, {'subject__name': 'MÉTODOS NUMÉRICOS Y PROGRAMACIÓN', 'teacher__name': 'GENARO RODRIGUEZ', 'number': 90, 'year': 2024, 'period': 3}, {'subject__name': 'BALONCESTO (ELT-001 Electiva I (Artes y Deportes))', 'teacher__name': 'FRANCISCO JOSE AYBAR', 'number': 90, 'year': 2021, 'period': 3}, {'subject__name': 'INTRODUCCIÓN A LA INFORMÁTICA', 'teacher__name': 'ALEXANDRA HENRIQUEZ', 'number': 82, 'year': 2021, 'period': 3}, {'subject__name': 'GEOMETRÍA DESCRIPTIVA', 'teacher__name': 'NERY DE ANG. GRULLON REYES', 'number': 83, 'year': 2021, 'period': 3}, {'subject__name': 'LENGUA ESPAÑOLA Y TÉCNICA DE LA EXPRESIÓN I', 'teacher__name': 'JOSE LEOPOLDO FRANCO', 'number': 92, 'year': 2021, 'period': 3}, {'subject__name': 'ÁLGEBRA SUPERIOR', 'teacher__name': 'ELISEO ANTONIO CABRERA', 'number': 83, 'year': 2021, 'period': 3}, {'subject__name': 'ORIENTACIÓN  UNIVERSITARIA', 'teacher__name': "ADRIAN D'OLEO, ANDREA DE LOS ANGELES CAPELLAN, ELOISA MARRERO, HAMLET X. ARIAS, JEANNE MARIA MENA GARCIA DE SO, JOSE ANTONIO CONSTANZO CONSTAN", 'number': 92, 'year': 2021, 'period': 3}, {'subject__name': 'TÉCNICAS DEL ESTUDIOS E INVESTIGACIÓN', 'teacher__name': 'CARLIXTO JULIAO', 'number': 90, 'year': 2022, 'period': 1}, {'subject__name': 'HISTORIA DE LA CULTURA UNIVERSAL', 'teacher__name': 'ANGELA CARINA QUEZADA', 'number': 90, 'year': 2022, 'period': 1}, {'subject__name': 'LENGUA ESPAÑOLA Y TÉCNICA DE LA EXPRESIÓN II', 'teacher__name': 'JOSE LEOPOLDO FRANCO', 'number': 91, 'year': 2022, 'period': 1}, {'subject__name': 'CÁLCULO DIFERENCIAL E INTEGRAL I', 'teacher__name': 'FELIX SEBASTIAN RODRIGUEZ', 'number': 88, 'year': 2022, 'period': 1}, {'subject__name': 'GEOMETRÍA ANALÍTICA', 'teacher__name': 'DIANA VITALINA QUEZADA', 'number': 83, 'year': 2022, 'period': 1}, {'subject__name': 'INTRODUCCIÓN A LA SOCIOLOGÍA', 'teacher__name': 'MANUEL RAMON SOSA PICHARDO', 'number': 83, 'year': 2022, 'period': 1}, {'subject__name': 'FÍSICA GENERAL I', 'teacher__name': 'KENY DAVID VALDEZ', 'number': 0, 'year': 2022, 'period': 2}, {'subject__name': 'HISTORIA DOMINICANA', 'teacher__name': 'BERKIS GRISETT SANTOS GIL', 'number': 94, 'year': 2022, 'period': 2}, {'subject__name': 'DIBUJO I', 'teacher__name': 'ADDYS IVELISSE MARIN GOMEZ', 'number': 0, 'year': 2022, 'period': 2}, {'subject__name': 'CÁLCULO DIFERENCIAL E INTEGRAL II', 'teacher__name': 'DOLLY MAGDALENA MARTINEZ PEREZ', 'number': 80, 'year': 2022, 'period': 2}, {'subject__name': 'ÁLGEBRA DE MATRICES', 'teacher__name': 'ALTAGRACIA ALCANTARA', 'number': 80, 'year': 2022, 'period': 2}, {'subject__name': 'QUÍMICA GENERAL I', 'teacher__name': 'ROSA ELBA VELOZ', 'number': 72, 'year': 2022, 'period': 2}, {'subject__name': 'FÍSICA GENERAL I', 'teacher__name': 'ALAN IGOR JORGE', 'number': 80, 'year': 2022, 'period': 3}, {'subject__name': 'INTRODUCCIÓN A LA INGENIERÍA DE SISTEMAS', 'teacher__name': 'HUGO JOSE PARADA', 'number': 95, 'year': 2022, 'period': 3}, {'subject__name': 'INSTALACIÓN Y MANTENIMIENTO DE MICROCOMPUTADORAS', 'teacher__name': 'CESAR ALEXANDER MOYA', 'number': 93, 'year': 2022, 'period': 3}, {'subject__name': 'TÉCNICAS DE PROGRAMACIÓN DE COMPUTADORA', 'teacher__name': 'NADIA MARIA DISLA', 'number': 96, 'year': 2022, 'period': 3}, {'subject__name': 'INGLÉS ELEMENTAL', 'teacher__name': 'YAIMI PANIAGUA', 'number': 90, 'year': 2022, 'period': 3}, {'subject__name': 'MATEMÁTICA DISCRETA I', 'teacher__name': 'GENARO RODRIGUEZ', 'number': 82, 'year': 2022, 'period': 3}, {'subject__name': 'INTRODUCCIÓN A LA ECONOMÍA', 'teacher__name': 'FELIX RAMÓN PEGUERO', 'number': 0, 'year': 2023, 'period': 1}, {'subject__name': 'LABORATORIO DE FÍSICA GENERAL I', 'teacher__name': 'ANNY LORENZO', 'number': 0, 'year': 2023, 'period': 1}, {'subject__name': 'ESTRUCTURA DE DATOS Y ALGORITMOS', 'teacher__name': 'BLADIMIR BÁEZ', 'number': 93, 'year': 2023, 'period': 1}, {'subject__name': 'INGLÉS TÉCNICO I', 'teacher__name': 'PRISCILLA PEREZ', 'number': 92, 'year': 2023, 'period': 1}, {'subject__name': 'ESTADÍSTICA DESCRIPTIVA', 'teacher__name': 'MIRIAM LANTIGUA', 'number': 86, 'year': 2023, 'period': 1}, {'subject__name': 'ÁLGEBRA LINEAL', 'teacher__name': 'JOEL DONATO COLLADO', 'number': 97, 'year': 2023, 'period': 1}, {'subject__name': 'PRINCIPIOS DE INGENIERÍA ELÉCTRICA', 'teacher__name': 'ELEAZAR GONZALEZ', 'number': 83, 'year': 2024, 'period': 3}, {'subject__name': 'INGENIERÍA ECONÓMICA', 'teacher__name': 'JUAN MIGUEL FRIAS', 'number': 0, 'year': 2025, 'period': 1}, {'subject__name': 'LENGUAJES DE CUARTA GENERACIÓN', 'teacher__name': 'PANTALEON MUESES', 'number': 86, 'year': 2025, 'period': 1}, {'subject__name': 'SISTEMAS DE INFORMACIÓN', 'teacher__name': 'LEONEL FEDERICO SAVERY GALARZA', 'number': 97, 'year': 2025, 'period': 1}, {'subject__name': 'INVESTIGACIÓN DE OPERACIONES II', 'teacher__name': 'ELISEO ANTONIO CABRERA', 'number': 83, 'year': 2025, 'period': 1}, {'subject__name': 'ELECTRÓNICA I', 'teacher__name': 'MANUEL EMILIO PEREZ SUAREZ', 'number': 85, 'year': 2025, 'period': 1}, {'subject__name': 'LABORATORIO DE ELECTRÓNICA I', 'teacher__name': 'ANEIKA ELIEZETH LUNA', 'number': 90, 'year': 2025, 'period': 1}, {'subject__name': 'PASANTIA FINAL', 'teacher__name': 'HÉCTOR  ANTONIO SANTILLAN', 'number': 0, 'year': 2025, 'period': 1}])

    # 3) Pasa las MATERIAS ACTUALES que está cursando ahora mismo
    materias_actuales = pd.DataFrame([{'subject__name': 'LENGUA ESPAÑOLA Y TÉCNICA DE LA EXPRESIÓN II', 'teacher__name': 'JOSE LEOPOLDO FRANCO'},
                                      {'subject__name': 'SIMULACIÓN DE SISTEMAS', 'teacher__name': ' AMBIORIX LIRIANO'}, {'subject__name': 'DIBUJO I', 'teacher__name': ' MARIA BETANIA ROQUE'}, {'subject__name': 'TEORÍA DE OPTIMIZACIÓN', 'teacher__name': ' FRANCIS ALCADIO MORA'}, {'subject__name': 'CIRCUITOS LÓGICOS', 'teacher__name': ' ROBIN PEÑA'}, {'subject__name': 'PASANTIA FINAL', 'teacher__name': ' HÉCTOR  ANTONIO SANTILLAN'}])

    # 4) Arma el DF de features SOLO con ese historial
    df_current = armar_df_actual_desde_historial(
        materias_actuales=materias_actuales,
        df_hist_est=df_hist_est,
        # Si quieres evitar fuga temporal, descomenta y ajusta:
        # current_year=2025, current_period=2
    )

    # 5) Predice
    ranking = predecir_riesgo(df_current, encoders, scaler, model, threshold)
    print("🔔 Materias con mayor probabilidad de dificultad (arriba = más riesgo):")
    print(ranking)
