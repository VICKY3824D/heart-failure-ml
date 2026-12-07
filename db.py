"""
db.py
Konfigurasi SQLAlchemy dan model tabel `pasien` untuk Heart Sense.
"""
from datetime import date, datetime, timezone
import os

from sqlalchemy import Boolean, Date, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DEFAULT_DATABASE_URL = "postgresql+psycopg2://postgres:postgres@localhost:5432/heart_sense"


class Base(DeclarativeBase):
    pass


class Pasien(Base):
    """Representasi tabel pasien di PostgreSQL."""

    __tablename__ = "pasien"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    date_of_birth: Mapped[date] = mapped_column(Date, nullable=False)
    anaemia: Mapped[bool] = mapped_column(Boolean, nullable=False)
    creatinine_phosphokinase: Mapped[float] = mapped_column(Float, nullable=False)
    diabetes: Mapped[bool] = mapped_column(Boolean, nullable=False)
    ejection_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    high_blood_pressure: Mapped[bool] = mapped_column(Boolean, nullable=False)
    platelets: Mapped[float] = mapped_column(Float, nullable=False)
    serum_creatinine: Mapped[float] = mapped_column(Float, nullable=False)
    serum_sodium: Mapped[float] = mapped_column(Float, nullable=False)
    sex: Mapped[bool] = mapped_column(Boolean, nullable=False)
    smoking: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    @property
    def age(self) -> int:
        return calculate_age(self.date_of_birth)

    def to_feature_dict(self) -> dict[str, float]:
        """Kembalikan nilai fitur numerik sesuai urutan input model ML."""
        return {
            "age": float(max(1, self.age)),
            "anaemia": float(int(self.anaemia)),
            "creatinine_phosphokinase": float(self.creatinine_phosphokinase),
            "diabetes": float(int(self.diabetes)),
            "ejection_fraction": float(self.ejection_fraction),
            "high_blood_pressure": float(int(self.high_blood_pressure)),
            "platelets": float(self.platelets),
            "serum_creatinine": float(self.serum_creatinine),
            "serum_sodium": float(self.serum_sodium),
            "sex": float(int(self.sex)),
            "smoking": float(int(self.smoking)),
        }

    def to_form_dict(self) -> dict[str, str]:
        """Kembalikan nilai string untuk mengisi form edit pasien."""
        return {
            "name": self.name,
            "date_of_birth": self.date_of_birth.isoformat(),
            "anaemia": "1" if self.anaemia else "0",
            "creatinine_phosphokinase": _format_num(self.creatinine_phosphokinase),
            "diabetes": "1" if self.diabetes else "0",
            "ejection_fraction": _format_num(self.ejection_fraction),
            "high_blood_pressure": "1" if self.high_blood_pressure else "0",
            "platelets": _format_num(self.platelets),
            "serum_creatinine": _format_num(self.serum_creatinine),
            "serum_sodium": _format_num(self.serum_sodium),
            "sex": "1" if self.sex else "0",
            "smoking": "1" if self.smoking else "0",
        }


def _format_num(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def calculate_age(dob: date, today: date | None = None) -> int:
    """Hitung usia pasien dalam tahun berdasarkan tanggal lahir."""
    ref = today or date.today()
    return ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))


_engine = None
_SessionLocal = None


def configure_db(database_url: str | None = None):
    """Inisialisasi ulang engine dan session factory SQLAlchemy."""
    global _engine, _SessionLocal
    url = database_url or os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL
    _engine = create_engine(url, pool_pre_ping=True)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def get_engine():
    if _engine is None:
        return configure_db()
    return _engine


def get_session():
    if _SessionLocal is None:
        configure_db()
    return _SessionLocal()


def init_db() -> str | None:
    """Buat tabel jika belum ada. Mengembalikan pesan error jika koneksi gagal."""
    try:
        Base.metadata.create_all(get_engine())
        return None
    except Exception as exc:
        return f"Database PostgreSQL belum terhubung ({type(exc).__name__}: {exc})."
