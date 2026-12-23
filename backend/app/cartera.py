"""
Cifras de la cartera completa: resumen por nivel de riesgo y cola de atención.

Se calculan una sola vez al arrancar y quedan en memoria, porque los clientes se
leen de un CSV que no cambia mientras la API corre. Con una base de datos viva
habría que decidir cada cuánto recalcular.
"""

from __future__ import annotations

from app import churn_model
from app.db import tabla_de_clientes
from app.features import add_silver_features

# SHAP cuesta mucho más que la predicción: solo se explican los clientes que el ranking puede mostrar.
MAXIMO_RANKING = 50

_resumen: dict | None = None
_ranking: list[dict] = []


def calcular() -> None:
    global _resumen, _ranking
    _resumen, _ranking = None, []

    clientes = tabla_de_clientes()
    if clientes.empty or not churn_model.modelo_listo():
        return

    filas = add_silver_features(clientes)
    filas["probabilidad"] = churn_model.probabilidades_en_lote(filas)
    filas["nivel"] = filas["probabilidad"].map(churn_model.nivel_riesgo)
    filas["gasto"] = filas["total_spend"].astype(float)

    # "En juego" = cuánto gasta el cliente, ponderado por lo probable que es perderlo.
    filas["en_juego"] = filas["probabilidad"] * filas["gasto"]
    primeros = filas.sort_values("en_juego", ascending=False, kind="stable").head(MAXIMO_RANKING)

    _ranking = [
        {
            "id": int(id_cliente),
            "prob_churn": round(float(fila["probabilidad"]), 4),
            "nivel_riesgo": fila["nivel"],
            "gasto_total": float(fila["gasto"]),
            "motivo_principal": motivo,
        }
        for (id_cliente, fila), motivo in zip(primeros.iterrows(), churn_model.motivos_principales(primeros))
    ]

    por_nivel = filas["nivel"].value_counts()
    _resumen = {
        "total_clientes": len(filas),
        "por_nivel": {nivel: int(por_nivel.get(nivel, 0)) for nivel in ("BAJO", "MEDIO", "ALTO")},
        "gasto_total": round(float(filas["gasto"].sum()), 2),
        "gasto_en_riesgo_alto": round(float(filas.loc[filas["nivel"] == "ALTO", "gasto"].sum()), 2),
    }


def resumen() -> dict | None:
    return _resumen


def ranking(limite: int) -> list[dict]:
    return _ranking[:limite]
