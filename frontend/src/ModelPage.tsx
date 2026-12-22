import { useEffect, useState } from "react";
import { api, message, type Metrics } from "./api";

const percent = (v: number) => `${(v * 100).toFixed(1)}%`;

export function ModelPage() {
  const [m, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    api<Metrics>("/model").then(setMetrics, (e) => setError(message(e)));
  }, []);
  if (!m) return error ? <p className="error" role="alert">{error}</p> : <p className="quiet">Loading…</p>;

  const { recovery: r, risk } = m;
  return (
    <article className="model">
      <h1>How well the model works</h1>
      <p>
        Everything here was measured on {m.data.test.toLocaleString("en")} simulated patients that the model never saw.
        No real patient data was used, so these numbers say nothing about real hospitals.
      </p>

      <h2>Days to recovery</h2>
      <table>
        <thead><tr><th>Method</th><th>Average error</th><th>RMSE</th><th>R²</th></tr></thead>
        <tbody>
          <tr><td>Procedure average only</td><td>{r.baseline_procedure_average.mae} days</td><td>{r.baseline_procedure_average.rmse}</td><td>{r.baseline_procedure_average.r2}</td></tr>
          {r.comparison.map((c) => (
            <tr key={c.model} className={c.model === "LightGBM" ? "chosen" : ""}>
              <td>{c.model}{c.model === "LightGBM" && " (used here)"}</td><td>{c.test.mae} days</td><td>{c.test.rmse}</td><td>{c.test.r2}</td>
            </tr>
          ))}
          <tr><td>Best possible on this data</td><td>{r.best_possible.mae} days</td><td>{r.best_possible.rmse}</td><td>{r.best_possible.r2}</td></tr>
        </tbody>
      </table>
      <p className="quiet">The simulator adds random variation, so no model can beat the last row.</p>

      <h2>How the twin improves with readings</h2>
      <table>
        <thead><tr><th>Daily readings</th><th>Average error</th><th>Truth inside the 80% range</th></tr></thead>
        <tbody>
          {m.twin.map((t) => <tr key={t.days_observed}><td>{t.days_observed || "None"}</td><td>{t.mae} days</td><td>{percent(t.coverage_80)}</td></tr>)}
        </tbody>
      </table>

      <h2>Are the what-if results right?</h2>
      <p>The simulator knows the true effect of each change, so the model's answer can be checked.</p>
      <table>
        <thead><tr><th>Change</th><th>Model says</th><th>Truth</th></tr></thead>
        <tbody>
          {m.what_if.map((w) => <tr key={w.change}><td>{w.change}</td><td>{w.predicted_pct}%</td><td>{w.true_pct}%</td></tr>)}
        </tbody>
      </table>
      <p>
        The benefit of steps is overstated. Frail patients both walk less and recover more slowly, and frailty is not
        recorded, so the model credits walking with some of what frailty caused. Real hospital data has the same problem.
      </p>

      <h2>Complication risk</h2>
      <p>
        {risk.model}, with a ROC AUC of {risk.roc_auc} (best possible {risk.best_possible_roc_auc}) and a Brier score of {risk.brier}.
        Only {percent(risk.complication_rate)} of patients have a complication. Always answering "no" would score{" "}
        {percent(risk.always_no_accuracy)} accuracy, so accuracy is a poor measure here. At a cut-off of {risk.threshold}, the
        model finds {percent(risk.recall)} of complications, and {percent(risk.precision)} of its alarms are correct.
      </p>

      <h2>Compared with the paper</h2>
      <p>
        The <a href="https://doi.org/10.1109/InCoWoCo68239.2025.11407091">MediDT paper</a> reports an average error of{" "}
        {m.paper.mae} days and an R² of {m.paper.r2}. This app is a later, separate implementation on different synthetic
        data, so the two sets of numbers are not comparable.
      </p>
    </article>
  );
}
