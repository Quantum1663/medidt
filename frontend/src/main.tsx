import "@fontsource-variable/atkinson-hyperlegible-next";
import { StrictMode, useCallback, useEffect, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { HashRouter, Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { api, ApiError, message, sentence, STATUS, type PatientRow } from "./api";
import { ModelPage } from "./ModelPage";
import { PatientForm } from "./PatientForm";
import { PatientPage } from "./PatientPage";
import "./style.css";

type Session = { email: string };

function SignIn({ onSignedIn }: { onSignedIn: (s: Session) => void }) {
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const body = Object.fromEntries(new FormData(event.currentTarget));
      onSignedIn(await api<Session>(`/auth/${creating ? "register" : "login"}`, "POST", body));
    } catch (e) {
      setError(message(e));
      setBusy(false);
    }
  }

  return (
    <main className="sign-in">
      <svg viewBox="0 0 400 120" aria-hidden="true">
        <path className="area" d="M0,104C110,100 150,28 400,6L400,34C210,48 150,104 0,104Z" />
        <path className="line current" d="M0,104C130,102 170,34 400,18" />
        {[[30, 101], [70, 93], [110, 80], [150, 62]].map(([cx, cy]) => <circle key={cx} className="dot" cx={cx} cy={cy} r="5" />)}
      </svg>
      <h1>MediDT</h1>
      <p>Forecast how long a patient will take to recover, correct it with each new reading, and test what a different routine might change.</p>
      <form onSubmit={submit}>
        <label>Email<input name="email" type="email" autoComplete="email" required /></label>
        <label>Password<input name="password" type="password" minLength={8} autoComplete={creating ? "new-password" : "current-password"} required /></label>
        {creating && <p className="quiet">Use at least 8 characters.</p>}
        {error && <p className="error" role="alert">{error}</p>}
        <button className="primary" disabled={busy}>{creating ? "Create account" : "Sign in"}</button>
      </form>
      <button className="plain" onClick={() => { setCreating(!creating); setError(""); }}>
        {creating ? "I already have an account" : "Create an account"}
      </button>
      <p className="quiet">Demonstration on synthetic data. Not for clinical use.</p>
    </main>
  );
}

function Ward({ session, onSignOut }: { session: Session; onSignOut: () => void }) {
  const [patients, setPatients] = useState<PatientRow[] | null>(null);
  const [error, setError] = useState("");
  const path = useLocation().pathname;

  const load = useCallback(() => {
    api<PatientRow[]>("/patients").then(setPatients, (e) => {
      if (e instanceof ApiError && e.status === 401) onSignOut();
      else setError(message(e));
    });
  }, [onSignOut]);
  useEffect(load, [load]);
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [path]);

  const signOut = () => api("/auth/logout", "POST").then(onSignOut, (e) => setError(message(e)));
  const addSamples = () => api("/patients/samples", "POST").then(load, (e) => setError(message(e)));

  return (
    <div className={path === "/" ? "shell home" : "shell"}>
      <nav aria-label="Patients">
        <Link to="/" className="brand">MediDT</Link>
        {error && <p className="error" role="alert">{error}</p>}
        <ul>
          {patients?.map((p) => (
            <li key={p.id}>
              <NavLink to={`/patients/${p.id}`}>
                <b>{p.name}</b>
                <span className="when">{p.current.days <= p.today ? "Recovered" : `Day ${Math.round(p.current.days)}`}</span>
                <span className="quiet">{sentence(p.procedure)}</span>
                <span className={`status ${p.status}`}>{STATUS[p.status]}</span>
              </NavLink>
            </li>
          ))}
        </ul>
        <Link className="button" to="/new">Add patient</Link>
        <footer>
          <Link to="/model">How well it works</Link>
          <span className="quiet email">{session.email}</span>
          <button className="plain" onClick={signOut}>Sign out</button>
        </footer>
      </nav>
      <main>
        <Link className="back" to="/">All patients</Link>
        <Routes>
          <Route path="/" element={
            <div className="welcome">
              {patients?.length === 0 ? (
                <>
                  <h1>No patients yet</h1>
                  <p>Load five invented patients to see the twin at work, or add your own.</p>
                  <button className="primary" onClick={addSamples}>Load sample patients</button>
                </>
              ) : patients && (
                <>
                  <h1>Choose a patient</h1>
                  <p>{summary(patients)}</p>
                </>
              )}
            </div>
          } />
          <Route path="/new" element={<PatientForm key="new" onSaved={load} />} />
          <Route path="/patients/:id" element={<Keyed><PatientPage onChanged={load} /></Keyed>} />
          <Route path="/patients/:id/edit" element={<PatientForm key="edit" onSaved={load} />} />
          <Route path="/model" element={<ModelPage />} />
          <Route path="*" element={<p>This page does not exist.</p>} />
        </Routes>
      </main>
    </div>
  );
}

function summary(patients: PatientRow[]) {
  const behind = patients.filter((p) => p.status === "behind").map((p) => p.name);
  if (!behind.length) return "Nobody is behind their forecast.";
  return `${behind.join(", ")} ${behind.length === 1 ? "is" : "are"} behind the original forecast.`;
}

/** Remounts the page when the patient changes, so no state leaks between patients. */
function Keyed({ children }: { children: React.ReactNode }) {
  return <div key={useLocation().pathname}>{children}</div>;
}

function App() {
  const [session, setSession] = useState<Session | null | undefined>(undefined);
  const signedOut = useCallback(() => setSession(null), []);
  useEffect(() => {
    api<Session>("/auth/me").then(setSession, signedOut);
  }, [signedOut]);
  if (session === undefined) return null;
  return session ? <Ward session={session} onSignOut={signedOut} /> : <SignIn onSignedIn={setSession} />;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode><HashRouter><App /></HashRouter></StrictMode>,
);
