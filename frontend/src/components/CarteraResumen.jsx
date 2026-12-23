import { useEffect, useState } from "react";
import { obtenerRankingCartera, obtenerResumenCartera } from "../api.js";
import { ETIQUETAS_CONTRATO, TONO_POR_NIVEL, dinero } from "../constants.js";
import Stamp from "./Stamp.jsx";

function describirMotivo(motivo) {
  if (!motivo) return "Sin motivo destacado";
  return `${motivo.feature_label}: ${ETIQUETAS_CONTRATO[motivo.valor_cliente] ?? motivo.valor_cliente}`;
}

export default function CarteraResumen({ apiArriba, idElegido, onElegir }) {
  const [resumen, setResumen] = useState(null);
  const [ranking, setRanking] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!apiArriba) return;
    let cancelado = false;
    Promise.all([obtenerResumenCartera(), obtenerRankingCartera()])
      .then(([datosResumen, datosRanking]) => {
        if (cancelado) return;
        setResumen(datosResumen);
        setRanking(datosRanking.clientes);
        setError(null);
      })
      .catch((err) => {
        if (!cancelado) setError(err.message);
      });
    return () => {
      cancelado = true;
    };
  }, [apiArriba]);

  if (error) return <p className="error-text">{error}</p>;
  if (!resumen) return null;

  const enAlto = resumen.por_nivel.ALTO;
  const porcentajeAlto = Math.round((enAlto / resumen.total_clientes) * 100);

  return (
    <div className="resumen fade-in">
      <dl className="cifras">
        <div className="cifra">
          <dt>Clientes en cartera</dt>
          <dd>{resumen.total_clientes.toLocaleString("es-CL")}</dd>
        </div>
        <div className="cifra cifra--alerta">
          <dt>En riesgo alto</dt>
          <dd>
            {enAlto.toLocaleString("es-CL")} <small>{porcentajeAlto}%</small>
          </dd>
        </div>
        <div className="cifra">
          <dt>Gasto de los clientes en riesgo alto</dt>
          <dd>{dinero.format(resumen.gasto_en_riesgo_alto)}</dd>
        </div>
      </dl>

      <h3 className="result__subtitle">Cola de atención</h3>
      <p className="panel__hint">A quién contactar primero: probabilidad de abandono por gasto total.</p>
      <ol className="cola">
        {ranking.map((c) => (
          <li key={c.id}>
            <button
              type="button"
              className="cola__fila"
              aria-current={c.id === idElegido ? "true" : undefined}
              onClick={() => onElegir(c.id)}
            >
              <span className="cola__id">{c.id}</span>
              <Stamp tone={TONO_POR_NIVEL[c.nivel_riesgo]} value={c.nivel_riesgo} size="sm" />
              <span className="cola__prob">{Math.round(c.prob_churn * 100)}%</span>
              <span className="cola__motivo">{describirMotivo(c.motivo_principal)}</span>
              <span className="cola__gasto">{dinero.format(c.gasto_total)}</span>
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}
