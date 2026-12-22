import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  api, ApiError, message, sentence, STATUS,
  type Answer, type Changes, type Forecast, type Patient, type WhatIf,
} from "./api";
import { Drivers, RecoveryChart } from "./Chart";

const LEVERS: [keyof Changes, string, number, number, number][] = [
  ["daily_steps", "Steps a day", 0, 12000, 100],
  ["sleep_hours", "Sleep a night (hours)", 3, 11, 0.1],
  ["sleep_quality", "Sleep quality (1 to 10)", 1, 10, 1],
  ["pain", "Pain (0 to 10)", 0, 10, 1],
];
const show = (value: number) => value.toLocaleString("en", { maximumFractionDigits: 1 });

export function PatientPage({ onChanged }: { onChanged: () => void }) {
  const { id } = useParams();
  const navigate = useNavigate();
  const [patient, setPatient] = useState<Patient | null>(null);
  const [forecast, setForecast] = useState<Forecast | null>(null);
  const [changes, setChanges] = useState<Changes>({});
  const [scenario, setScenario] = useState<WhatIf | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([api<Patient>(`/patients/${id}`), api<Forecast>(`/patients/${id}/forecast`)]).then(
      ([p, f]) => {
        setPatient(p);
        setForecast(f);
      },
      (e) => setError(message(e)),
    );
  }, [id]);

  useEffect(() => {
    if (!Object.keys(changes).length) return setScenario(null);
    const abort = new AbortController();
    const timer = setTimeout(() => {
      api<WhatIf>(`/patients/${id}/what-if`, "POST", changes, abort.signal).then(
        (result) => {
          setScenario(result);
          setError("");
        },
        (e) => !abort.signal.aborted && setError(message(e)),
      );
    }, 150);
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [id, changes, forecast]);

  const updateForecast = useCallback(
    (f: Forecast) => {
      setForecast(f);
      onChanged();
    },
    [onChanged],
  );

  if (!patient || !forecast)
    return error ? <p className="error" role="alert">{error}</p> : <p className="quiet">Loading…</p>;

  async function remove() {
    if (!window.confirm(`Delete ${patient!.name} and all their readings? This cannot be undone.`)) return;
    try {
      await api(`/patients/${id}`, "DELETE");
      onChanged();
      navigate("/");
    } catch (e) {
      setError(message(e));
    }
  }

  const { current, original, risk, status, today } = forecast;
  const recovered = current.days <= today;
  const difference = Math.round(current.days) - Math.round(original.days);

  return (
    <>
      <header className="patient-head">
        <div>
          <h1>{patient.name}</h1>
          <p className="quiet">
            {sentence(patient.procedure)}, age {patient.age}
            {today > 0 && `, day ${today}`}
          </p>
        </div>
        <div className="actions">
          <a className="button" href={`/api/patients/${id}/export.xlsx`} download>Export to Excel</a>
          <Link className="button" to={`/patients/${id}/edit`}>Edit</Link>
          <button onClick={remove}>Delete</button>
        </div>
      </header>
      {error && <p className="error" role="alert">{error}</p>}

      <section className="headline">
        <div>
          <p className="hero">{recovered ? `Recovered by day ${today}` : `Day ${Math.round(current.days)}`}</p>
          <p>
            {recovered
              ? "The latest readings put this patient past the recovery target."
              : `Expected recovery. Most likely between day ${Math.round(current.low)} and day ${Math.round(current.high)}.`}
          </p>
        </div>
        <dl>
          <div>
            <dt>Progress</dt>
            <dd><span className={`status ${status}`}>{STATUS[status]}</span></dd>
          </div>
          <div>
            <dt>Original forecast</dt>
            <dd>
              Day {Math.round(original.days)}
              {difference !== 0 && !recovered && <small> now {Math.abs(difference)} {Math.abs(difference) === 1 ? "day" : "days"} {difference > 0 ? "later" : "sooner"}</small>}
            </dd>
          </div>
          <div>
            <dt>Complication risk</dt>
            <dd>{Math.round(risk.probability * 100)}% <small>{risk.band}</small></dd>
          </div>
        </dl>
      </section>

      <RecoveryChart forecast={forecast} scenario={scenario} />

      <div className="columns">
        <WhatIfPanel patient={patient} changes={changes} scenario={scenario} onChange={setChanges} />
        <Assistant key={id} patientId={patient.id} onScenario={setChanges} />
        <section>
          <h2>What shapes this forecast</h2>
          <p className="quiet">Effect on the original forecast, compared with the average patient.</p>
          <Drivers drivers={forecast.drivers} />
        </section>
        <Readings patientId={patient.id} forecast={forecast} onUpdate={updateForecast} />
      </div>
    </>
  );
}

function WhatIfPanel({ patient, changes, scenario, onChange }: {
  patient: Patient; changes: Changes; scenario: WhatIf | null; onChange: (c: Changes) => void;
}) {
  const active = Object.keys(changes).length > 0;
  const saved = scenario?.days_saved ?? 0;
  return (
    <section>
      <div className="section-head">
        <h2>What if</h2>
        {active && <button className="plain" onClick={() => onChange({})}>Reset</button>}
      </div>
      {LEVERS.map(([key, label, min, max, step]) => {
        const value = changes[key] ?? patient[key];
        return (
          <label className="lever" key={key}>
            <span>{label}</span>
            <output>
              {show(value)}
              {value !== patient[key] && <small> now {show(patient[key])}</small>}
            </output>
            <input
              type="range" min={min} max={Math.max(max, patient[key])} step={step} value={value}
              onChange={(e) => {
                const next = { ...changes, [key]: e.target.valueAsNumber };
                if (next[key] === patient[key]) delete next[key];
                onChange(next);
              }}
            />
          </label>
        );
      })}
      <p className="result" aria-live="polite">
        {!active || !scenario
          ? "Move a slider to compare a different routine from today onwards."
          : Math.abs(saved) < 0.1
            ? "This change makes almost no difference."
            : <><b>{Math.abs(saved).toFixed(1)} days {saved > 0 ? "sooner" : "later"}</b>, around day {Math.round(scenario.scenario.days)}.</>}
      </p>
      {scenario?.warnings.map((w) => <p className="caution" key={w}>{w}</p>)}
      <p className="quiet">The effect of steps is overstated by the model. <Link to="/model">See the check</Link></p>
    </section>
  );
}

type Turn = { question: string; reply?: Answer; error?: string };
const SUGGESTIONS = ["How is recovery going?", "What if they walk 2,000 more steps a day?", "What if they sleep an hour more?"];

function Assistant({ patientId, onScenario }: { patientId: number; onScenario: (c: Changes) => void }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const log = useRef<HTMLDivElement>(null);
  const busy = turns.length > 0 && !turns.at(-1)!.reply && !turns.at(-1)!.error;

  useEffect(() => {
    log.current?.scrollTo({ top: log.current.scrollHeight });
  }, [turns]);

  async function ask(question: string) {
    if (busy || question.trim().length < 2) return;
    const history = turns.filter((t) => t.reply).slice(-4).flatMap((t) => [
      { role: "user", content: t.question },
      { role: "assistant", content: t.reply!.answer },
    ]);
    setDraft("");
    setTurns((all) => [...all, { question }]);
    const finish = (result: Partial<Turn>) => setTurns((all) => [...all.slice(0, -1), { question, ...result }]);
    try {
      const reply = await api<Answer>(`/patients/${patientId}/ask`, "POST", { question, history });
      finish({ reply });
      const run = reply.steps.findLast((s) => s.tool === "run_what_if");
      if (run) onScenario(run.arguments);
    } catch (e) {
      finish({ error: message(e) });
    }
  }

  return (
    <section>
      <h2>Ask about this patient</h2>
      <div className="log" ref={log} aria-live="polite">
        {turns.length === 0 && (
          <div className="suggestions">
            {SUGGESTIONS.map((s) => <button key={s} onClick={() => ask(s)}>{s}</button>)}
          </div>
        )}
        {turns.map((t, i) => (
          <div key={i}>
            <p className="question">{t.question}</p>
            {t.reply && <p>{t.reply.answer}</p>}
            {t.reply && (
              <p className="quiet">
                {t.reply.source === "llm" ? "Written by a language model from this forecast" : "Written by fixed rules, no language model"}
                {t.reply.steps.some((s) => s.tool === "run_what_if") && ". The change is drawn on the chart"}.
              </p>
            )}
            {t.error && <p className="error">{t.error}</p>}
            {!t.reply && !t.error && <p className="quiet">Working…</p>}
          </div>
        ))}
      </div>
      <form className="ask" onSubmit={(e: FormEvent) => { e.preventDefault(); ask(draft); }}>
        <input aria-label="Your question" maxLength={500} placeholder="Ask a question" value={draft} onChange={(e) => setDraft(e.target.value)} />
        <button className="primary" disabled={busy}>Ask</button>
      </form>
    </section>
  );
}

function Readings({ patientId, forecast, onUpdate }: { patientId: number; forecast: Forecast; onUpdate: (f: Forecast) => void }) {
  const [day, setDay] = useState(String(forecast.today + 1));
  const [score, setScore] = useState("");
  const [error, setError] = useState("");

  async function send(request: Promise<Forecast>) {
    setError("");
    try {
      const updated = await request;
      onUpdate(updated);
      setDay(String(updated.today + 1));
      setScore("");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : message(e));
    }
  }

  return (
    <section>
      <h2>Readings</h2>
      <p className="quiet">A recovery score from 0 to 100, such as a rescaled QoR-15 questionnaire. Each one updates the forecast.</p>
      <form
        className="reading"
        onSubmit={(e) => {
          e.preventDefault();
          send(api(`/patients/${patientId}/observations`, "POST", { day: Number(day), recovery_index: Number(score) }));
        }}
      >
        <label>Day<input type="number" required min={1} max={365} value={day} onChange={(e) => setDay(e.target.value)} /></label>
        <label>Score<input type="number" required min={0} max={100} step={0.1} value={score} onChange={(e) => setScore(e.target.value)} /></label>
        <button className="primary">Add reading</button>
      </form>
      {error && <p className="error" role="alert">{error}</p>}
      {forecast.observations.length > 0 && (
        <div className="scroll">
          <table>
            <thead><tr><th>Day</th><th>Score</th><th><span className="hidden">Remove</span></th></tr></thead>
            <tbody>
              {[...forecast.observations].reverse().map((o) => (
                <tr key={o.day}>
                  <td>{o.day}</td>
                  <td>{o.recovery_index}</td>
                  <td>
                    <button className="plain" aria-label={`Remove the reading for day ${o.day}`} onClick={() => send(api(`/patients/${patientId}/observations/${o.day}`, "DELETE"))}>
                      Remove
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

