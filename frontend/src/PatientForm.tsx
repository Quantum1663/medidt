import { useEffect, useState, type FormEvent } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, message, sentence, type Patient, type PatientInput } from "./api";

const PROCEDURES = ["appendectomy", "pneumonia", "caesarean", "hip_replacement", "knee_replacement", "cardiac_bypass"];
const EMPTY: PatientInput = {
  name: "", procedure: "knee_replacement", age: 60, male: false, bmi: 27, severity: 3, smoker: false,
  diabetes: false, hypertension: false, copd: false, heart_failure: false, ckd: false, daily_steps: 3000,
  sleep_hours: 7, sleep_quality: 6, pain: 4, resting_hr: 74, systolic_bp: 125, spo2: 97, baseline_index: 45,
};

type NumberKey = { [K in keyof PatientInput]: PatientInput[K] extends number ? K : never }[keyof PatientInput];
type FlagKey = Exclude<{ [K in keyof PatientInput]: PatientInput[K] extends boolean ? K : never }[keyof PatientInput], "male">;

const NUMBERS: { title: string; fields: [NumberKey, string, number, number, number][] }[] = [
  {
    title: "Condition at the start",
    fields: [
      ["severity", "Severity, 1 mild to 5 critical", 1, 5, 1],
      ["baseline_index", "Starting recovery score, 0 to 85", 0, 85, 1],
      ["resting_hr", "Resting heart rate (bpm)", 30, 200, 1],
      ["systolic_bp", "Systolic blood pressure (mmHg)", 60, 260, 1],
      ["spo2", "Oxygen saturation (%)", 70, 100, 1],
    ],
  },
  {
    title: "Daily life",
    fields: [
      ["daily_steps", "Steps a day", 0, 20000, 10],
      ["sleep_hours", "Sleep a night (hours)", 0, 14, 0.1],
      ["sleep_quality", "Sleep quality, 1 poor to 10 good", 1, 10, 1],
      ["pain", "Pain, 0 none to 10 worst", 0, 10, 1],
    ],
  },
];
const FLAGS: [FlagKey, string][] = [
  ["diabetes", "Diabetes"], ["hypertension", "Hypertension"], ["copd", "COPD"],
  ["heart_failure", "Heart failure"], ["ckd", "Kidney disease"], ["smoker", "Smoker"],
];

export function PatientForm({ onSaved }: { onSaved: () => void }) {
  const { id } = useParams();
  const navigate = useNavigate();
  const [form, setForm] = useState<PatientInput | null>(id ? null : EMPTY);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (id) api<Patient>(`/patients/${id}`).then(setForm, (e) => setError(message(e)));
  }, [id]);

  if (!form) return error ? <p className="error" role="alert">{error}</p> : <p className="quiet">Loading…</p>;
  const set = (change: Partial<PatientInput>) => setForm({ ...form, ...change });

  async function submit(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError("");
    try {
      const saved = await api<Patient>(id ? `/patients/${id}` : "/patients", id ? "PUT" : "POST", form);
      onSaved();
      navigate(`/patients/${saved.id}`);
    } catch (e) {
      setError(message(e));
      setSaving(false);
    }
  }

  const number = ([key, label, min, max, step]: (typeof NUMBERS)[0]["fields"][0] | [NumberKey, string, number, number, number]) => (
    <label key={key}>
      {label}
      <input
        type="number" required min={min} max={max} step={step}
        value={Number.isNaN(form[key]) ? "" : form[key]}
        onChange={(e) => set({ [key]: e.target.valueAsNumber })}
      />
    </label>
  );

  return (
    <form className="record" onSubmit={submit}>
      <h1>{id ? "Edit patient" : "New patient"}</h1>
      <p className="quiet">Use invented details only. This app is a demonstration, not a medical record system.</p>
      <fieldset>
        <legend>Patient</legend>
        <label>Name<input required maxLength={80} value={form.name} onChange={(e) => set({ name: e.target.value })} /></label>
        <label>
          Procedure or illness
          <select
            value={form.procedure}
            onChange={(e) => set({ procedure: e.target.value, ...(e.target.value === "caesarean" && { male: false }) })}
          >
            {PROCEDURES.map((p) => <option key={p} value={p}>{sentence(p)}</option>)}
          </select>
        </label>
        <label>
          Sex
          <select value={form.male ? "male" : "female"} disabled={form.procedure === "caesarean"} onChange={(e) => set({ male: e.target.value === "male" })}>
            <option value="female">Female</option>
            <option value="male">Male</option>
          </select>
        </label>
        {number(["age", "Age", 18, 100, 1])}
        {number(["bmi", "BMI", 12, 60, 0.1])}
      </fieldset>
      {NUMBERS.map((group) => (
        <fieldset key={group.title}>
          <legend>{group.title}</legend>
          {group.fields.map(number)}
        </fieldset>
      ))}
      <fieldset className="flags">
        <legend>Existing conditions</legend>
        {FLAGS.map(([key, label]) => (
          <label key={key}><input type="checkbox" checked={form[key]} onChange={(e) => set({ [key]: e.target.checked })} />{label}</label>
        ))}
      </fieldset>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="actions">
        <button className="primary" disabled={saving}>{saving ? "Saving…" : "Save patient"}</button>
        <button type="button" onClick={() => navigate(-1)}>Cancel</button>
      </div>
    </form>
  );
}
