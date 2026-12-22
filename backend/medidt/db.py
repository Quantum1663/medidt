import os
from datetime import UTC, datetime

from sqlalchemy import CheckConstraint, ForeignKey, String, UniqueConstraint, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

URL = os.getenv("DATABASE_URL") or "sqlite:///./medidt.db"
if URL.startswith(("postgres://", "postgresql://")):  # hosted providers omit the driver
    URL = "postgresql+psycopg://" + URL.split("://", 1)[1]

engine = create_engine(
    URL, pool_pre_ping=True, connect_args={"check_same_thread": False} if "sqlite" in URL else {}
)
if "sqlite" in URL:

    @event.listens_for(engine, "connect")
    def _enforce_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")


SessionLocal = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    password_hash: Mapped[str] = mapped_column(String(200))


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(default=lambda: datetime.now(UTC).replace(tzinfo=None))
    name: Mapped[str] = mapped_column(String(80))
    procedure: Mapped[str] = mapped_column(String(40))
    age: Mapped[int]
    male: Mapped[bool]
    bmi: Mapped[float]
    severity: Mapped[int]
    smoker: Mapped[bool]
    diabetes: Mapped[bool]
    hypertension: Mapped[bool]
    copd: Mapped[bool]
    heart_failure: Mapped[bool]
    ckd: Mapped[bool]
    daily_steps: Mapped[int]
    sleep_hours: Mapped[float]
    sleep_quality: Mapped[int]
    pain: Mapped[int]
    resting_hr: Mapped[int]
    systolic_bp: Mapped[int]
    spo2: Mapped[int]
    baseline_index: Mapped[int]
    observations: Mapped[list["Observation"]] = relationship(
        order_by="Observation.day", cascade="all, delete-orphan", passive_deletes=True
    )


class Observation(Base):
    __tablename__ = "observations"
    __table_args__ = (
        UniqueConstraint("patient_id", "day"),
        CheckConstraint("recovery_index BETWEEN 0 AND 100"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"))
    day: Mapped[int]
    recovery_index: Mapped[float]


def get_db():
    with SessionLocal() as db:
        yield db
