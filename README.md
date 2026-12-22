# MediDT

MediDT forecasts how long a patient will take to recover, corrects that forecast as measurements arrive, and
estimates what a different routine might change.

![A patient page: the forecast, the measured scores and a what-if scenario](docs/patient.png)

> **Demonstration only.** The models are trained on simulated patients. Do not use this for real care, and do not
> enter real patient details.

## What it does

- **Forecast.** A LightGBM model predicts days to recovery from 19 inputs: procedure, demographics, comorbidities,
  activity, sleep, pain and vitals. The forecast includes an 80% range and the factors that shaped it.
- **Digital twin.** Each recovery score you record updates the forecast with Bayes' rule, so it moves from what is
  typical for similar patients towards what this patient is doing.
- **What-if.** Change steps, sleep or pain and see the new recovery curve. Only the days still to come are affected.
- **Complication risk.** A second model estimates the chance of a complication.
- **Assistant.** Ask questions in plain English. A language model picks a tool, the forecasting code runs it, and any
  answer containing a number that no tool produced is discarded. Without an API key, fixed rules answer instead.
- **Excel export.** Predicted and measured recovery, merged day by day, with a chart.

## Run it

With Docker:

```bash
cp .env.example .env      # then set JWT_SECRET and POSTGRES_PASSWORD
docker compose up --build
```

Open http://localhost:8000, create an account and choose **Load sample patients**.

Without Docker you need Python 3.12+ and Node 22+. This uses SQLite:

```bash
cd frontend && npm ci && npm run build && cd ../backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn medidt.main:app
```

The first start trains the models, which takes about 10 seconds. To use a language model in the assistant, set
`GROQ_API_KEY`. For frontend work, run `npm run dev` beside the API.

## Results

Measured on 1,600 simulated patients held out from training. `python -m medidt.train` reproduces every number and
writes them to [`backend/artifacts/metrics.json`](backend/artifacts/metrics.json).

| Days to recovery | Average error (MAE) | RMSE | R² |
|---|---|---|---|
| Average for the procedure | 9.24 | 13.79 | 0.712 |
| Random forest | 6.15 | 9.72 | 0.857 |
| Ridge regression | 5.62 | 8.67 | 0.886 |
| **LightGBM (used)** | **5.56** | **8.50** | **0.891** |
| Best possible on this data | 5.08 | 7.73 | 0.909 |

The last row comes from the simulator's own formula. It is the limit set by random variation.

| Daily readings recorded | Average error | Truth inside the 80% range |
|---|---|---|
| None | 5.96 days | 82.4% |
| 7 | 5.35 days | 82.2% |
| 14 | 4.49 days | 80.5% |

These rows cover the 1,452 test patients who took more than 14 days to recover.

**Complication risk:** ROC AUC 0.780, against a best possible 0.793. Complications are rare (6.3%), so accuracy is
misleading: always answering "no" scores 93.7%. At the chosen cut-off, recall is 49.5% and precision 18.3%.

### Are the what-if answers right?

Observational data cannot answer this, but a simulator can, because the true effects are known.

| Change | Model | Truth |
|---|---|---|
| 2,000 more steps a day | -5.8% | -3.9% |
| 1 more hour of sleep | -4.1% | -4.6% |
| Pain lower by 2 points | -3.9% | -4.3% |

The model overstates the benefit of steps. The simulator gives each patient a frailty level that lowers activity and
slows recovery, and the model never sees it. This is unmeasured confounding, and real records have it too.

## How it works

```
React ── /api ── FastAPI ─┬─ predictor.py   forecast, drivers, what-if
                          │     ├─ LightGBM forecast (the prior)
                          │     └─ twin.py  Bayesian update on readings
                          ├─ assistant.py   Groq tool calls, or fixed rules
                          ├─ export.py      Excel report
                          └─ SQLAlchemy ─── PostgreSQL or SQLite
```

- `simulate.py` creates the patients. Its coefficients are illustrative assumptions, not clinical estimates.
- The recovery curve is `100 - (100 - start) * exp(-rate * (day / days_to_recover) ^ shape)`, scaled so that it
  reaches 90, the definition of recovered, on `days_to_recover`.
- The twin holds a grid of 241 recovery times and 25 curve shapes, and weights each pair by how well it explains the
  readings.
- LightGBM has monotonic constraints, so a forecast can never get longer because a patient walks more.
- Accounts use scrypt password hashes and an HTTP-only session cookie. Each account sees only its own patients.
- The assistant sends the forecast and the question to Groq, but not the patient's name.

## Limits

- Synthetic data only. Accuracy on real patients is unknown.
- What-if results are associations and can be biased, as shown above.
- The twin assumes that measurement errors are independent and bell-shaped, so one mistyped score can move the
  forecast noticeably.
- There is no login rate limit or database migration tool yet. Both are needed before a public deployment.

## Tests

```bash
cd backend && ruff check . && python -m pytest
```

CI runs the tests on SQLite and PostgreSQL, then builds and starts the Docker stack.

## Relation to the paper

This is a later, separate implementation of the ideas in *MediDT: Digital Twin-Based Predictive Analytics for
Personalized Patient Recovery* (IEEE InCoWoCo 2025,
[doi:10.1109/InCoWoCo68239.2025.11407091](https://doi.org/10.1109/InCoWoCo68239.2025.11407091)) by Mahek Mukadam,
Mohammed Nadeem Shaikh, Mariyam Usmani, Shreeya Kalwar, Mohammad Sami Ansari and Arshi Khan.

It is not the code or the data behind the paper. The paper reports MAE 2.3 days, RMSE 3.8 days, R² 0.91 and 89.7% risk
accuracy on its own synthetic dataset. The two sets of results are not comparable.
