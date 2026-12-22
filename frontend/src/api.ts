export type Estimate = { days: number; low: number; high: number };
export type Status = "no_data" | "on_track" | "ahead" | "behind";
export type Risk = { probability: number; band: "low" | "moderate" | "high" };
export type Reading = { day: number; recovery_index: number };

export type PatientInput = {
  name: string;
  procedure: string;
  age: number;
  male: boolean;
  bmi: number;
  severity: number;
  smoker: boolean;
  diabetes: boolean;
  hypertension: boolean;
  copd: boolean;
  heart_failure: boolean;
  ckd: boolean;
  daily_steps: number;
  sleep_hours: number;
  sleep_quality: number;
  pain: number;
  resting_hr: number;
  systolic_bp: number;
  spo2: number;
  baseline_index: number;
};
export type Patient = PatientInput & { id: number };

export type PatientRow = {
  id: number;
  name: string;
  procedure: string;
  age: number;
  today: number;
  status: Status;
  current: Estimate;
  risk: Risk;
};

export type Forecast = {
  today: number;
  status: Status;
  original: Estimate;
  current: Estimate;
  risk: Risk;
  trajectory: { day: number; original: number; low: number; mid: number; high: number }[];
  observations: Reading[];
  drivers: { feature: string; label: string; days: number }[];
};

export type Changes = Partial<Record<"daily_steps" | "sleep_hours" | "sleep_quality" | "pain", number>>;

export type WhatIf = {
  scenario: Estimate;
  days_saved: number;
  trajectory: { day: number; mid: number }[];
  warnings: string[];
};

export type Answer = {
  answer: string;
  source: "llm" | "rules";
  steps: { tool: string; arguments: Changes }[];
};

type Scores = { mae: number; rmse: number; r2: number };
export type Metrics = {
  data: { patients: number; train: number; validation: number; test: number };
  recovery: Scores & {
    baseline_procedure_average: Scores;
    best_possible: Scores;
    comparison: { model: string; validation_mae: number; test: Scores }[];
  };
  risk: Record<
    | "threshold" | "complication_rate" | "roc_auc" | "best_possible_roc_auc" | "brier"
    | "accuracy" | "always_no_accuracy" | "precision" | "recall" | "f1",
    number
  > & { model: string };
  twin: { days_observed: number; mae: number; coverage_80: number; patients: number }[];
  what_if: { change: string; patients: number; predicted_pct: number; true_pct: number }[];
  paper: { mae: number; rmse: number; r2: number; risk_accuracy: number; risk_f1: number };
};

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

function describe(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail))
    return detail
      .map((d) => {
        const field = d.loc?.length > 1 ? `${String(d.loc.at(-1)).replaceAll("_", " ")}: ` : "";
        return field + String(d.msg).replace(/^Value error, /, "");
      })
      .join(" ");
  return "Something went wrong. Try again.";
}

export async function api<T>(path: string, method = "GET", body?: unknown, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      signal,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new ApiError("Cannot reach the server. Check your connection and try again.", 0);
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(describe(data?.detail), response.status);
  return data as T;
}

export const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
export const words = (value: string) => value.replaceAll("_", " ");
export const sentence = (value: string) => words(value).replace(/^./, (c) => c.toUpperCase());

export const STATUS: Record<Status, string> = {
  no_data: "No readings yet",
  on_track: "On track",
  ahead: "Ahead of forecast",
  behind: "Behind forecast",
};
