# generar_dataset.py
import json
import pandas as pd
from pathlib import Path

JSON_PATH = "calificaciones.json"
CSV_OUT = "dataset_estudiantes.csv"

def cargar_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    # Limpiezas básicas
    df["user__username"] = df["user__username"].astype(str).str.upper()
    df["subject__name"]  = df["subject__name"].astype(str).str.strip()
    df["teacher__name"]  = df["teacher__name"].astype(str).str.strip().replace({"": "DESCONOCIDO"})
    df["number"]         = pd.to_numeric(df["number"], errors="coerce").fillna(0).astype(float)
    df["year"]           = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)
    df["period"]         = pd.to_numeric(df["period"], errors="coerce").fillna(0).astype(int)
    return df

def definir_target(df):
    # Sencillo y explícito: 1 si nota >= 70, si no 0
    df["target"] = (df["number"] >= 70).astype(int)
    return df

def agregar_historial(df):
    # Orden correcto para construir "histórico previo"
    df = df.sort_values(["user__username", "year", "period"]).reset_index(drop=True)
    g = df.groupby("user__username", group_keys=False)

    # Materias previas contadas antes de la fila actual
    df["num_previous_subjects"] = g.cumcount()

    # Aprobadas previas (cumsum del target, desplazado una fila)
    df["passed_previous"] = g["target"].apply(lambda s: s.shift().fillna(0).cumsum()).astype(int)

    # Reprobadas previas = cursadas previas - aprobadas previas
    df["failed_previous"] = (df["num_previous_subjects"] - df["passed_previous"]).astype(int)

    # Promedio previo = promedio acumulado de "number" sin incluir la fila actual
    df["avg_grade_previous"] = g["number"].apply(lambda s: s.shift().expanding().mean()).fillna(0)

    return df

def main():
    if not Path(JSON_PATH).exists():
        raise FileNotFoundError(f"No encuentro {JSON_PATH}. Pon el archivo junto al script.")
    df = cargar_json(JSON_PATH)
    df = definir_target(df)
    df = agregar_historial(df)
    # Guardar
    df.to_csv(CSV_OUT, index=False)
    print(f"✅ Dataset generado: {CSV_OUT}")
    print(df.head(10))

if __name__ == "__main__":
    main()
