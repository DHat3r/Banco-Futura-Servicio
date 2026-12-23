"""Tests de /cartera/resumen y /cartera/ranking contra la muestra versionada."""

import app.db as db


def _todos_los_scores(client) -> dict[int, dict]:
    """Puntúa cliente por cliente con el endpoint individual, como referencia independiente del lote."""
    return {i: client.get(f"/cliente/{i}/churn").json() for i in db._ids_ordenados}


def test_resumen_coincide_con_la_suma_de_las_predicciones_individuales(client):
    scores = _todos_los_scores(client)

    resumen = client.get("/cartera/resumen").json()

    assert resumen["total_clientes"] == len(scores)
    for nivel in ("BAJO", "MEDIO", "ALTO"):
        assert resumen["por_nivel"][nivel] == sum(s["nivel_riesgo"] == nivel for s in scores.values())
    esperado = sum(
        float(db._clientes[i]["total_spend"]) for i, s in scores.items() if s["nivel_riesgo"] == "ALTO"
    )
    assert abs(resumen["gasto_en_riesgo_alto"] - esperado) < 0.01


def test_ranking_ordena_por_dinero_en_juego_y_coincide_con_la_ficha(client):
    scores = _todos_los_scores(client)

    ranking = client.get("/cartera/ranking").json()["clientes"]

    assert len(ranking) == 10
    en_juego = {i: s["prob_churn"] * float(db._clientes[i]["total_spend"]) for i, s in scores.items()}
    mejores = sorted(en_juego.values(), reverse=True)[:10]
    for fila, valor in zip(ranking, mejores):
        assert abs(en_juego[fila["id"]] - valor) < 0.5  # el endpoint individual redondea a 4 decimales
        assert fila["prob_churn"] == scores[fila["id"]]["prob_churn"]
        assert fila["motivo_principal"]["impacto"] > 0


def test_cartera_no_expone_la_columna_churn(client):
    for fila in client.get("/cartera/ranking?limite=50").json()["clientes"]:
        assert set(fila) == {"id", "prob_churn", "nivel_riesgo", "gasto_total", "motivo_principal"}


def test_limite_fuera_de_rango_responde_422(client):
    assert client.get("/cartera/ranking?limite=0").status_code == 422
    assert client.get("/cartera/ranking?limite=51").status_code == 422
