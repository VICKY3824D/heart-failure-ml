"""
heart_api.py
Heart Sense - Aplikasi Flask untuk manajemen pasien gagal jantung (PostgreSQL)
serta prediksi risiko kematian (DEATH_EVENT) menggunakan model Machine Learning.

Halaman:
  /                      -> Dashboard tabel pasien & status prediksi
  /dashboard/            -> Dashboard tabel pasien & status prediksi
  /patients/new          -> Tambah pasien baru
  /patients/<id>         -> Detail pasien & hasil prediksi
  /patients/<id>/edit    -> Edit data pasien
  /patients/<id>/delete  -> Hapus data pasien (POST)
  /heart/                -> Form prediksi cepat (tanpa simpan ke DB)
  /heart/result/         -> Hasil prediksi cepat (POST dari form)
  /heart/model/          -> Performa model, perbandingan model, dan grafik

Jalankan:
    python heart_api.py
lalu buka http://127.0.0.1:5000/
"""
from datetime import date
import json
import os

import joblib
import pandas as pd
import sklearn
from flask import Flask, abort, redirect, render_template, request, url_for
from sqlalchemy import select

from db import Pasien, calculate_age, get_session, init_db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "heart_model.joblib")
INFO_FILE = os.path.join(BASE_DIR, "model_info.json")

app = Flask(__name__)

# ----------------------------------------------------------------------
# Definisi field form. Urutan FEATURE_NAMES HARUS sama dengan saat training
# (lihat FEATURES di create_model/heart_failure/save_model.py).
# min/max hanya batas kewajaran input dan mencegah nilai negatif pada fitur non-negatif.
# ----------------------------------------------------------------------
FIELDS = [
    {"name": "age", "label": "Usia", "unit": "tahun", "type": "number", "min": 1, "max": 120, "step": "1", "example": 60},
    {"name": "anaemia", "label": "Anemia", "type": "binary", "options": [("0", "Tidak"), ("1", "Ya")]},
    {"name": "creatinine_phosphokinase", "label": "Creatinine Phosphokinase (CPK)", "unit": "mcg/L", "type": "number", "min": 1, "max": 20000, "step": "1", "example": 250},
    {"name": "diabetes", "label": "Diabetes", "type": "binary", "options": [("0", "Tidak"), ("1", "Ya")]},
    {"name": "ejection_fraction", "label": "Ejection Fraction", "unit": "%", "type": "number", "min": 5, "max": 90, "step": "1", "example": 38},
    {"name": "high_blood_pressure", "label": "Hipertensi", "type": "binary", "options": [("0", "Tidak"), ("1", "Ya")]},
    {"name": "platelets", "label": "Trombosit (Platelets)", "unit": "kiloplatelets/mL", "type": "number", "min": 10000, "max": 1000000, "step": "any", "example": 262000},
    {"name": "serum_creatinine", "label": "Serum Creatinine", "unit": "mg/dL", "type": "number", "min": 0.1, "max": 15, "step": "any", "example": 1.1},
    {"name": "serum_sodium", "label": "Serum Sodium", "unit": "mEq/L", "type": "number", "min": 100, "max": 160, "step": "1", "example": 137},
    {"name": "sex", "label": "Jenis Kelamin", "type": "binary", "options": [("1", "Laki-laki"), ("0", "Perempuan")]},
    {"name": "smoking", "label": "Merokok", "type": "binary", "options": [("0", "Tidak"), ("1", "Ya")]},
]
FEATURE_NAMES = [f["name"] for f in FIELDS]
CLINICAL_FIELDS = [f for f in FIELDS if f["name"] != "age"]

# ----------------------------------------------------------------------
# Muat model & info sekali saat aplikasi mulai (tidak per request)
# ----------------------------------------------------------------------
MODEL = None
INFO = None
LOAD_ERROR = None
try:
    MODEL = joblib.load(MODEL_FILE)
except Exception as e:  # file belum ada / versi sklearn tidak cocok
    LOAD_ERROR = (f"Model tidak dapat dimuat ({type(e).__name__}). Jalankan ulang "
                  "create_model/heart_failure/save_model.py di environment yang sama.")
try:
    with open(INFO_FILE, encoding="utf-8") as f:
        INFO = json.load(f)
except Exception:
    INFO = None

# Inisialisasi skema database saat startup (non-fatal jika DB belum menyala)
DB_INIT_ERROR = init_db()


def version_warning():
    """Peringatan jika versi scikit-learn saat training berbeda dengan saat ini."""
    if INFO and INFO.get("sklearn_version") != sklearn.__version__:
        return (f"Model dilatih dengan scikit-learn {INFO['sklearn_version']}, sedangkan aplikasi "
                f"memakai {sklearn.__version__}. Latih ulang model agar hasil konsisten.")
    return None


def parse_form(form, fields=FIELDS):
    """Validasi input form parameter ML. Mengembalikan (values, errors)."""
    values, errors = {}, {}
    for f in fields:
        raw = (form.get(f["name"]) or "").strip()
        if raw == "":
            errors[f["name"]] = "Wajib diisi."
            continue
        if f["type"] == "binary":
            if raw not in [o[0] for o in f["options"]]:
                errors[f["name"]] = "Pilihan tidak valid."
            else:
                values[f["name"]] = float(raw)
            continue
        try:
            v = float(raw)
        except ValueError:
            errors[f["name"]] = "Harus berupa angka."
            continue
        if v < 0:
            errors[f["name"]] = "Nilai tidak boleh negatif."
        elif not (f["min"] <= v <= f["max"]):
            errors[f["name"]] = f"Di luar rentang wajar ({f['min']} - {f['max']})."
        else:
            values[f["name"]] = v
    return values, errors


def parse_patient_form(form):
    """Validasi form data pasien (identitas + parameter klinis)."""
    values, errors = parse_form(form, fields=CLINICAL_FIELDS)

    name = " ".join((form.get("name") or "").strip().split())
    if sum(1 for ch in name if ch.isalpha()) < 2:
        errors["name"] = "Nama minimal harus mengandung 2 huruf."
    else:
        values["name"] = name

    dob_raw = (form.get("date_of_birth") or "").strip()
    if not dob_raw:
        errors["date_of_birth"] = "Tanggal lahir wajib diisi."
    else:
        try:
            dob = date.fromisoformat(dob_raw)
        except ValueError:
            errors["date_of_birth"] = "Format tanggal lahir tidak valid."
        else:
            today = date.today()
            if dob > today:
                errors["date_of_birth"] = "Tanggal lahir tidak boleh merujuk pada masa depan."
            elif calculate_age(dob, today) > 120:
                errors["date_of_birth"] = "Usia tidak valid (maksimal 120 tahun)."
            else:
                values["date_of_birth"] = dob

    return values, errors


def predict_from_features(feature_dict):
    """Jalankan prediksi ML dari dict fitur. Mengembalikan dict hasil atau None jika model gagal dimuat."""
    if MODEL is None:
        return None
    df_input = pd.DataFrame([[feature_dict[n] for n in FEATURE_NAMES]], columns=FEATURE_NAMES)
    pred = int(MODEL.predict(df_input)[0])
    prob_dead = float(MODEL.predict_proba(df_input)[0][1])
    status = "Deceased (Meninggal)" if pred == 1 else "Survived (Bertahan hidup)"
    return {
        "pred": pred,
        "status": status,
        "prob_dead": round(prob_dead * 100, 1),
        "prob_survive": round((1 - prob_dead) * 100, 1),
    }


def format_clinical_rows(feature_dict):
    """Susun daftar (label, nilai_terformat) untuk tabel detail."""
    rows = []
    for f in FIELDS:
        val = feature_dict[f["name"]]
        if f["type"] == "binary":
            key = str(int(val))
            shown = dict(f["options"]).get(key, key)
        else:
            shown = int(val) if float(val).is_integer() else val
        rows.append((f["label"] + (f" ({f['unit']})" if f.get("unit") else ""), shown))
    return rows


# ----------------------------------------------------------------------
# Routes: Dashboard & CRUD Pasien
# ----------------------------------------------------------------------
@app.route("/")
@app.route("/dashboard/")
def dashboard():
    patients_data = []
    db_error = None
    try:
        init_err = init_db()
        if init_err:
            db_error = init_err
        else:
            with get_session() as session:
                patients = session.scalars(select(Pasien).order_by(Pasien.id.desc())).all()
                for p in patients:
                    pred_info = predict_from_features(p.to_feature_dict())
                    patients_data.append({"patient": p, "prediction": pred_info})
    except Exception as exc:
        db_error = f"Gagal memuat data pasien ({type(exc).__name__}: {exc})."

    high_risk_count = sum(
        1 for item in patients_data if item["prediction"] and item["prediction"]["pred"] == 1
    )
    low_risk_count = sum(
        1 for item in patients_data if item["prediction"] and item["prediction"]["pred"] == 0
    )

    return render_template(
        "dashboard.html",
        patients_data=patients_data,
        total_patients=len(patients_data),
        high_risk_count=high_risk_count,
        low_risk_count=low_risk_count,
        db_error=db_error,
        load_error=LOAD_ERROR,
        warning=version_warning(),
        active="dashboard",
    )


@app.route("/patients/new", methods=["GET", "POST"])
def patient_create():
    if request.method == "GET":
        return render_template(
            "patient_form.html",
            fields=CLINICAL_FIELDS,
            form={},
            errors={},
            mode="create",
            today=date.today().isoformat(),
            load_error=LOAD_ERROR,
            warning=version_warning(),
            active="dashboard",
        )

    values, errors = parse_patient_form(request.form)
    if errors:
        return render_template(
            "patient_form.html",
            fields=CLINICAL_FIELDS,
            form=request.form,
            errors=errors,
            mode="create",
            today=date.today().isoformat(),
            load_error=LOAD_ERROR,
            warning=version_warning(),
            active="dashboard",
        ), 400

    init_err = init_db()
    if init_err:
        return render_template(
            "patient_form.html",
            fields=CLINICAL_FIELDS,
            form=request.form,
            errors={},
            db_error=init_err,
            mode="create",
            today=date.today().isoformat(),
            load_error=LOAD_ERROR,
            warning=version_warning(),
            active="dashboard",
        ), 500

    patient = Pasien(
        name=values["name"],
        date_of_birth=values["date_of_birth"],
        anaemia=bool(int(values["anaemia"])),
        creatinine_phosphokinase=values["creatinine_phosphokinase"],
        diabetes=bool(int(values["diabetes"])),
        ejection_fraction=values["ejection_fraction"],
        high_blood_pressure=bool(int(values["high_blood_pressure"])),
        platelets=values["platelets"],
        serum_creatinine=values["serum_creatinine"],
        serum_sodium=values["serum_sodium"],
        sex=bool(int(values["sex"])),
        smoking=bool(int(values["smoking"])),
    )
    with get_session() as session:
        session.add(patient)
        session.commit()
        session.refresh(patient)

    return redirect(url_for("patient_detail", patient_id=patient.id))


@app.route("/patients/<int:patient_id>")
def patient_detail(patient_id):
    with get_session() as session:
        patient = session.get(Pasien, patient_id)
    if patient is None:
        abort(404)

    features = patient.to_feature_dict()
    prediction = predict_from_features(features)
    rows = format_clinical_rows(features)

    return render_template(
        "patient_detail.html",
        patient=patient,
        prediction=prediction,
        rows=rows,
        model_name=INFO["best_model"] if INFO else "-",
        load_error=LOAD_ERROR,
        warning=version_warning(),
        active="dashboard",
    )


@app.route("/patients/<int:patient_id>/edit", methods=["GET", "POST"])
def patient_edit(patient_id):
    with get_session() as session:
        patient = session.get(Pasien, patient_id)
    if patient is None:
        abort(404)

    if request.method == "GET":
        return render_template(
            "patient_form.html",
            fields=CLINICAL_FIELDS,
            form=patient.to_form_dict(),
            errors={},
            mode="edit",
            patient=patient,
            today=date.today().isoformat(),
            load_error=LOAD_ERROR,
            warning=version_warning(),
            active="dashboard",
        )

    values, errors = parse_patient_form(request.form)
    if errors:
        return render_template(
            "patient_form.html",
            fields=CLINICAL_FIELDS,
            form=request.form,
            errors=errors,
            mode="edit",
            patient=patient,
            today=date.today().isoformat(),
            load_error=LOAD_ERROR,
            warning=version_warning(),
            active="dashboard",
        ), 400

    with get_session() as session:
        db_patient = session.get(Pasien, patient_id)
        if db_patient is None:
            abort(404)
        db_patient.name = values["name"]
        db_patient.date_of_birth = values["date_of_birth"]
        db_patient.anaemia = bool(int(values["anaemia"]))
        db_patient.creatinine_phosphokinase = values["creatinine_phosphokinase"]
        db_patient.diabetes = bool(int(values["diabetes"]))
        db_patient.ejection_fraction = values["ejection_fraction"]
        db_patient.high_blood_pressure = bool(int(values["high_blood_pressure"]))
        db_patient.platelets = values["platelets"]
        db_patient.serum_creatinine = values["serum_creatinine"]
        db_patient.serum_sodium = values["serum_sodium"]
        db_patient.sex = bool(int(values["sex"]))
        db_patient.smoking = bool(int(values["smoking"]))
        session.commit()

    return redirect(url_for("patient_detail", patient_id=patient_id))


@app.route("/patients/<int:patient_id>/delete", methods=["POST"])
def patient_delete(patient_id):
    with get_session() as session:
        patient = session.get(Pasien, patient_id)
        if patient is None:
            abort(404)
        session.delete(patient)
        session.commit()
    return redirect(url_for("dashboard"))


# ----------------------------------------------------------------------
# Routes: Prediksi Manual & Halaman Model
# ----------------------------------------------------------------------
@app.route("/heart/")
def index():
    return render_template("index.html", fields=FIELDS, form={}, errors={},
                           load_error=LOAD_ERROR, warning=version_warning(), active="predict")


@app.route("/heart/result/", methods=["POST"])
def prediction_result():
    values, errors = parse_form(request.form)
    if errors or MODEL is None:
        return render_template("index.html", fields=FIELDS, form=request.form, errors=errors,
                               load_error=LOAD_ERROR, warning=version_warning(), active="predict"), 400

    prediction = predict_from_features(values)
    rows = format_clinical_rows(values)

    return render_template("result.html", rows=rows, pred=prediction["pred"], status=prediction["status"],
                           prob_dead=prediction["prob_dead"], prob_survive=prediction["prob_survive"],
                           model_name=INFO["best_model"] if INFO else "-",
                           warning=version_warning(), active="predict")


@app.route("/heart/model/")
def model_page():
    return render_template("model_page.html", info=INFO, load_error=LOAD_ERROR,
                           warning=version_warning(), active="model_page")


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    app.run(host=host, port=port)
