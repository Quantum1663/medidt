from io import BytesIO

from fastapi.testclient import TestClient
from openpyxl import load_workbook

from medidt.main import app

from .conftest import PATIENT, sign_up


def test_everything_needs_sign_in(client):
    for method, path in [
        ("get", "/api/patients"), ("post", "/api/patients/samples"), ("get", "/api/patients/1"),
        ("get", "/api/patients/1/forecast"), ("get", "/api/patients/1/export.xlsx"),
        ("delete", "/api/patients/1"),
    ]:  # fmt: skip
        assert getattr(client, method)(path).status_code == 401


def test_accounts(client):
    sign_up(client, "Someone@Example.com")
    assert client.get("/api/auth/me").json() == {"email": "someone@example.com"}
    creds = {"email": "someone@example.com", "password": "correct horse"}
    assert client.post("/api/auth/register", json=creds).status_code == 409
    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/auth/login", json=creds | {"password": "wrong horse"}).status_code == 401
    assert client.post("/api/auth/login", json=creds | {"email": "x@y.zz"}).status_code == 401
    assert client.post("/api/auth/login", json=creds).status_code == 200


def test_tampered_session_is_rejected(client):
    client.cookies.set("medidt_session", "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0.")
    assert client.get("/api/auth/me").status_code == 401


def test_one_account_cannot_reach_anothers_patient(client, patient):
    with TestClient(app) as other:
        sign_up(other, "b@example.com")
        assert other.get("/api/patients").json() == []
        assert other.get(patient).status_code == 404
        assert other.put(patient, json=PATIENT).status_code == 404
        assert other.delete(patient).status_code == 404
        assert other.post(f"{patient}/observations", json={"day": 1, "recovery_index": 5}).status_code == 404
        assert other.post(f"{patient}/ask", json={"question": "how long?"}).status_code == 404
        assert other.get(f"{patient}/export.xlsx").status_code == 404


def test_impossible_values_are_rejected(client, patient):
    for bad in (
        {"age": 7}, {"spo2": 101}, {"procedure": "brain_swap"}, {"name": "  "},
        {"procedure": "caesarean", "male": True},
    ):  # fmt: skip
        assert client.post("/api/patients", json=PATIENT | bad).status_code == 422
    for bad in ({"day": 0, "recovery_index": 50}, {"day": 3, "recovery_index": 101}):
        assert client.post(f"{patient}/observations", json=bad).status_code == 422
    assert client.post(f"{patient}/what-if", json={"age": 20}).status_code == 422


def test_edit_and_delete(client, patient):
    assert client.put(patient, json=PATIENT | {"pain": 1}).json()["pain"] == 1
    client.post(f"{patient}/observations", json={"day": 1, "recovery_index": 50})
    assert client.delete(patient).status_code == 204
    assert client.get(patient).status_code == 404


def test_poor_readings_lengthen_the_forecast(client, patient):
    first = client.get(f"{patient}/forecast").json()
    assert first["status"] == "no_data"
    assert first["current"] == first["original"]
    for day in (4, 8, 12):
        now = client.post(f"{patient}/observations", json={"day": day, "recovery_index": 46}).json()
    assert now["status"] == "behind"
    assert now["today"] == 12
    assert now["current"]["days"] > first["current"]["days"]
    assert now["original"] == first["original"]


def test_a_reading_for_the_same_day_replaces_the_old_one(client, patient):
    client.post(f"{patient}/observations", json={"day": 3, "recovery_index": 50})
    r = client.post(f"{patient}/observations", json={"day": 3, "recovery_index": 55}).json()
    assert r["observations"] == [{"day": 3, "recovery_index": 55}]
    assert client.delete(f"{patient}/observations/3").json()["observations"] == []


def test_what_if(client, patient):
    r = client.post(f"{patient}/what-if", json={"daily_steps": 6000, "sleep_hours": 7.5}).json()
    assert r["days_saved"] > 0
    assert r["warnings"] == []
    nothing = client.post(f"{patient}/what-if", json={}).json()
    assert nothing["days_saved"] == 0
    extreme = client.post(f"{patient}/what-if", json={"daily_steps": 20000}).json()
    assert "outside the range" in extreme["warnings"][0]


def test_what_if_after_recovery_saves_nothing(client, patient):
    client.post(f"{patient}/observations", json={"day": 200, "recovery_index": 99})
    assert client.post(f"{patient}/what-if", json={"daily_steps": 6000}).json()["days_saved"] == 0


def test_export_merges_predicted_and_measured(client, patient):
    client.put(patient, json=PATIENT | {"name": "=1+1"})
    client.post(f"{patient}/observations", json={"day": 5, "recovery_index": 58})
    book = load_workbook(BytesIO(client.get(f"{patient}/export.xlsx").content))
    assert book["Summary"]["B2"].value == "'=1+1"
    rows = list(book["Predicted vs measured"].iter_rows(min_row=2, max_col=7, values_only=True))
    assert [r[0] for r in rows] == list(range(len(rows)))  # one row per day
    assert rows[5][5] == 58
    assert rows[5][6] == round(58 - rows[5][1], 1)
    assert rows[6][5] is None


def test_samples_fill_an_empty_list_once(client):
    sign_up(client)
    assert client.post("/api/patients/samples").status_code == 201
    rows = client.get("/api/patients").json()
    assert len(rows) == 5
    assert {"behind", "no_data"} <= {r["status"] for r in rows}
    assert client.post("/api/patients/samples").status_code == 409


def test_drivers_name_absent_conditions(client, patient):
    labels = {d["label"] for d in client.get(f"{patient}/forecast").json()["drivers"]}
    assert "Diabetes" in labels
    assert not {"Smoking", "COPD", "Heart failure"} & labels
