import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from . import assistant, auth, predictor
from .db import Base, Observation, Patient, User, engine, get_db
from .export import workbook
from .samples import sample_patients
from .simulate import PROCEDURES
from .twin import MAX_DAYS


@asynccontextmanager
async def lifespan(_):
    Base.metadata.create_all(engine)
    predictor.models()  # load (or train) before the first request
    yield


app = FastAPI(
    title="MediDT", description="Digital twin for patient recovery. Synthetic data only.", lifespan=lifespan
)
Db = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(auth.current_user)]


# --- Schemas -----------------------------------------------------------------------


def _email(value: str) -> str:
    value = value.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
        raise ValueError("Enter a valid email address.")
    return value


def _name(value: str) -> str:
    if not value.strip():
        raise ValueError("Enter a name.")
    return value.strip()


class Credentials(BaseModel):
    email: Annotated[str, Field(max_length=254), AfterValidator(_email)]
    password: str = Field(min_length=8, max_length=128)


class PatientIn(BaseModel):
    name: Annotated[str, Field(max_length=80), AfterValidator(_name)]
    procedure: Literal[tuple(PROCEDURES)]
    age: int = Field(ge=18, le=100)
    male: bool
    bmi: float = Field(ge=12, le=60)
    severity: int = Field(ge=1, le=5)
    smoker: bool = False
    diabetes: bool = False
    hypertension: bool = False
    copd: bool = False
    heart_failure: bool = False
    ckd: bool = False
    daily_steps: int = Field(ge=0, le=20000)
    sleep_hours: float = Field(ge=0, le=14)
    sleep_quality: int = Field(ge=1, le=10)
    pain: int = Field(ge=0, le=10)
    resting_hr: int = Field(ge=30, le=200)
    systolic_bp: int = Field(ge=60, le=260)
    spo2: int = Field(ge=70, le=100)
    baseline_index: int = Field(ge=0, le=85)

    @model_validator(mode="after")
    def _consistent(self):
        if self.procedure == "caesarean" and self.male:
            raise ValueError("A caesarean cannot be recorded for a male patient.")
        return self


class PatientOut(PatientIn):
    model_config = ConfigDict(from_attributes=True)
    id: int


class ObservationIn(BaseModel):
    day: int = Field(ge=1, le=MAX_DAYS)
    recovery_index: float = Field(ge=0, le=100)


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    daily_steps: float | None = Field(None, ge=0, le=20000)
    sleep_hours: float | None = Field(None, ge=0, le=14)
    sleep_quality: float | None = Field(None, ge=1, le=10)
    pain: float | None = Field(None, ge=0, le=10)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    history: list[Message] = Field([], max_length=8)


# --- Accounts ----------------------------------------------------------------------


def _sign_in(response: Response, user: User):
    response.set_cookie(
        auth.COOKIE, auth.make_token(user), max_age=int(auth.LIFETIME.total_seconds()),
        httponly=True, samesite="lax", secure=os.getenv("COOKIE_SECURE") == "1",
    )  # fmt: skip
    return {"email": user.email}


@app.post("/api/auth/register", status_code=201)
def register(body: Credentials, response: Response, db: Db):
    user = User(email=body.email, password_hash=auth.hash_password(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        raise HTTPException(409, "An account with this email already exists.") from None
    return _sign_in(response, user)


@app.post("/api/auth/login")
def login(body: Credentials, response: Response, db: Db):
    user = db.scalar(select(User).where(User.email == body.email))
    if not auth.verify_password(body.password, user and user.password_hash):
        raise HTTPException(401, "Wrong email or password.")
    return _sign_in(response, user)


@app.post("/api/auth/logout", status_code=204)
def logout(response: Response):
    response.delete_cookie(auth.COOKIE)


@app.get("/api/auth/me")
def me(user: CurrentUser):
    return {"email": user.email}


# --- Patients ----------------------------------------------------------------------


def own_patient(patient_id: int, user: CurrentUser, db: Db) -> Patient:
    patient = db.get(Patient, patient_id)
    if patient is None or patient.owner_id != user.id:
        raise HTTPException(404, "Patient not found.")  # do not reveal that it exists
    return patient


OwnPatient = Annotated[Patient, Depends(own_patient)]


@app.get("/api/patients")
def list_patients(user: CurrentUser, db: Db):
    patients = db.scalars(
        select(Patient).where(Patient.owner_id == user.id).order_by(Patient.name)
        .options(selectinload(Patient.observations))
    )  # fmt: skip
    rows = []
    for p in patients:
        f = predictor.forecast(p)
        rows.append({
            "id": p.id, "name": p.name, "procedure": p.procedure, "age": p.age,
            "today": f["today"], "status": f["status"], "current": f["current"], "risk": f["risk"],
        })  # fmt: skip
    return rows


@app.post("/api/patients", status_code=201, response_model=PatientOut)
def create_patient(body: PatientIn, user: CurrentUser, db: Db):
    patient = Patient(owner_id=user.id, **body.model_dump())
    db.add(patient)
    db.commit()
    return patient


@app.post("/api/patients/samples", status_code=201)
def add_samples(user: CurrentUser, db: Db):
    if db.scalar(select(Patient.id).where(Patient.owner_id == user.id).limit(1)):
        raise HTTPException(409, "Sample patients can only be added to an empty list.")
    db.add_all(sample_patients(user.id))
    db.commit()


@app.get("/api/patients/{patient_id}", response_model=PatientOut)
def get_patient(patient: OwnPatient):
    return patient


@app.put("/api/patients/{patient_id}", response_model=PatientOut)
def update_patient(body: PatientIn, patient: OwnPatient, db: Db):
    for field, value in body.model_dump().items():
        setattr(patient, field, value)
    db.commit()
    return patient


@app.delete("/api/patients/{patient_id}", status_code=204)
def delete_patient(patient: OwnPatient, db: Db):
    db.delete(patient)
    db.commit()


@app.post("/api/patients/{patient_id}/observations", status_code=201)
def record_observation(body: ObservationIn, patient: OwnPatient, db: Db):
    """Add a reading, or replace the one already recorded for that day."""
    existing = next((o for o in patient.observations if o.day == body.day), None)
    if existing:
        existing.recovery_index = body.recovery_index
    else:
        patient.observations.append(Observation(**body.model_dump()))
    try:
        db.commit()
    except IntegrityError:
        raise HTTPException(409, "Another reading for this day was just saved. Try again.") from None
    db.refresh(patient)
    return predictor.forecast(patient)


@app.delete("/api/patients/{patient_id}/observations/{day}")
def delete_observation(day: int, patient: OwnPatient, db: Db):
    patient.observations = [o for o in patient.observations if o.day != day]
    db.commit()
    return predictor.forecast(patient)


# --- Twin --------------------------------------------------------------------------


@app.get("/api/patients/{patient_id}/forecast")
def get_forecast(patient: OwnPatient):
    return predictor.forecast(patient)


@app.post("/api/patients/{patient_id}/what-if")
def run_what_if(body: Scenario, patient: OwnPatient):
    return predictor.what_if(patient, body.model_dump(exclude_none=True))


@app.post("/api/patients/{patient_id}/ask")
def ask(body: Question, patient: OwnPatient):
    return assistant.ask(patient, body.question, [m.model_dump() for m in body.history])


@app.get("/api/patients/{patient_id}/export.xlsx")
def export(patient: OwnPatient):
    return Response(
        workbook(patient),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="medidt-patient-{patient.id}.xlsx"'},
    )


@app.get("/api/model")
def model():
    return predictor.model_metrics()


@app.get("/api/health")
def health(db: Db):
    db.execute(text("SELECT 1"))
    return {"status": "ok", "assistant": "llm" if os.getenv("GROQ_API_KEY") else "rules"}


_site = Path(os.getenv("MEDIDT_SITE", Path(__file__).parents[2] / "frontend" / "dist"))
if _site.is_dir():
    app.mount("/", StaticFiles(directory=_site, html=True), name="site")
