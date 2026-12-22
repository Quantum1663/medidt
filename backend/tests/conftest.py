import os
import tempfile

# Set before the app is imported. CI points TEST_DATABASE_URL at PostgreSQL.
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["MEDIDT_ARTIFACTS"] = tempfile.mkdtemp()
os.environ["JWT_SECRET"] = "test-secret-that-is-long-enough-for-hs256"
os.environ.pop("GROQ_API_KEY", None)

import pytest
from fastapi.testclient import TestClient

from medidt.db import Base, engine
from medidt.main import app

PATIENT = {
    "name": "Test Patient", "procedure": "knee_replacement", "age": 66, "male": False, "bmi": 29.5,
    "severity": 3, "diabetes": True, "daily_steps": 2500, "sleep_hours": 6, "sleep_quality": 5,
    "pain": 5, "resting_hr": 76, "systolic_bp": 132, "spo2": 96, "baseline_index": 45,
}  # fmt: skip


@pytest.fixture
def client():
    Base.metadata.drop_all(engine)
    with TestClient(app) as c:
        yield c


def sign_up(client, email="a@example.com"):
    r = client.post("/api/auth/register", json={"email": email, "password": "correct horse"})
    assert r.status_code == 201
    return client


@pytest.fixture
def patient(client):
    sign_up(client)
    r = client.post("/api/patients", json=PATIENT)
    assert r.status_code == 201, r.text
    return f"/api/patients/{r.json()['id']}"
