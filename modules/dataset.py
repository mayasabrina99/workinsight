"""Validasi, pemuatan, dan metadata dataset WorkInsight."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "employee_id", "employee_name", "department", "working_days",
    "attendance_days", "attendance_rate", "working_hours", "task_assigned",
    "task_completed", "task_completion_rate", "target_achievement",
    "quality_score", "overtime_hours", "late_days",
]

NUMERIC_COLUMNS = [
    "working_days", "attendance_days", "attendance_rate", "working_hours",
    "task_assigned", "task_completed", "task_completion_rate",
    "target_achievement", "quality_score", "overtime_hours", "late_days",
]

ATTRIBUTE_DESCRIPTIONS = {
    "employee_id": "ID unik sintetis karyawan.",
    "employee_name": "Nama fiktif untuk kebutuhan demonstrasi.",
    "department": "Departemen tempat karyawan dikelompokkan.",
    "working_days": "Jumlah hari kerja pada periode pengamatan.",
    "attendance_days": "Jumlah hari hadir pada periode pengamatan.",
    "attendance_rate": "Persentase hadir dibandingkan hari kerja.",
    "working_hours": "Rata-rata jam kerja per hari (deskriptif).",
    "task_assigned": "Jumlah tugas yang diberikan.",
    "task_completed": "Jumlah tugas yang diselesaikan.",
    "task_completion_rate": "Persentase tugas selesai dibandingkan tugas diberikan.",
    "target_achievement": "Persentase pencapaian target sintetis.",
    "quality_score": "Skor kualitas pekerjaan sintetis pada skala 0–100.",
    "overtime_hours": "Total jam lembur (deskriptif, bukan fitur clustering).",
    "late_days": "Jumlah hari terlambat (deskriptif).",
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Membaca CSV dan memberikan pesan yang jelas bila gagal."""
    try:
        return pd.read_csv(path)
    except FileNotFoundError as exc:
        raise ValueError(f"Dataset tidak ditemukan: {path}") from exc
    except Exception as exc:
        raise ValueError(f"Dataset tidak dapat dibaca: {exc}") from exc


def validate_dataset(df: pd.DataFrame, minimum_rows: int = 10) -> list[str]:
    """Mengembalikan daftar masalah; daftar kosong berarti dataset valid."""
    errors: list[str] = []
    if df.empty:
        return ["Dataset kosong dan tidak dapat dianalisis."]

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        errors.append("Kolom wajib belum tersedia: " + ", ".join(missing_columns))
        return errors
    if len(df) < minimum_rows:
        errors.append(f"Dataset minimal membutuhkan {minimum_rows} baris.")

    for column in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[column], errors="coerce")
        invalid = converted.isna() & df[column].notna()
        if invalid.any():
            errors.append(f"Kolom {column} memiliki {int(invalid.sum())} nilai nonnumerik.")

    numeric = df[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    attendance_invalid = (
        numeric["attendance_days"].notna()
        & numeric["working_days"].notna()
        & (numeric["attendance_days"] > numeric["working_days"])
    )
    task_invalid = (
        numeric["task_completed"].notna()
        & numeric["task_assigned"].notna()
        & (numeric["task_completed"] > numeric["task_assigned"])
    )
    if attendance_invalid.any():
        errors.append("attendance_days tidak boleh melebihi working_days.")
    if task_invalid.any():
        errors.append("task_completed tidak boleh melebihi task_assigned.")

    for column in ["attendance_rate", "task_completion_rate", "quality_score"]:
        valid = numeric[column].dropna()
        if ((valid < 0) | (valid > 100)).any():
            errors.append(f"Nilai {column} harus berada pada rentang 0–100.")
    target = numeric["target_achievement"].dropna()
    if ((target < 0) | (target > 150)).any():
        errors.append("target_achievement harus berada pada rentang 0–150.")
    return errors


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Fingerprint digunakan untuk mereset model saat dataset berubah."""
    hashed = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.sha256(hashed).hexdigest()

