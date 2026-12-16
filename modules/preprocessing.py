"""Tahapan preprocessing transparan untuk fitur clustering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .dataset import NUMERIC_COLUMNS

CLUSTER_FEATURES = [
    "attendance_rate",
    "task_completion_rate",
    "target_achievement",
    "quality_score",
]


@dataclass
class PreprocessResult:
    cleaned_data: pd.DataFrame
    scaled_features: np.ndarray
    scaler: StandardScaler
    report: dict[str, object]
    comparison: pd.DataFrame
    outlier_counts: pd.Series


def _iqr_bounds(series: pd.Series) -> tuple[float, float]:
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def preprocess_data(df: pd.DataFrame) -> PreprocessResult:
    """Membersihkan data, mengelola outlier, lalu melakukan StandardScaler."""
    if df.empty:
        raise ValueError("Dataset kosong tidak dapat diproses.")

    before_rows = len(df)
    cleaned = df.copy()
    missing_before = int(cleaned.isna().sum().sum())
    duplicate_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    for column in NUMERIC_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        median = cleaned[column].median()
        if pd.isna(median):
            raise ValueError(f"Kolom {column} tidak memiliki nilai numerik yang valid.")
        cleaned[column] = cleaned[column].fillna(median)

    cleaned["employee_id"] = cleaned["employee_id"].fillna("UNKNOWN").astype(str)
    cleaned["employee_name"] = cleaned["employee_name"].fillna("Nama Tidak Tersedia").astype(str)
    cleaned["department"] = cleaned["department"].fillna("Unknown").astype(str)

    # Menjaga hubungan logis pada kolom pembentuk rasio.
    cleaned["working_days"] = cleaned["working_days"].clip(lower=1)
    cleaned["attendance_days"] = np.minimum(
        cleaned["attendance_days"].clip(lower=0), cleaned["working_days"]
    )
    cleaned["task_assigned"] = cleaned["task_assigned"].clip(lower=1)
    cleaned["task_completed"] = np.minimum(
        cleaned["task_completed"].clip(lower=0), cleaned["task_assigned"]
    )
    cleaned["attendance_rate"] = (
        cleaned["attendance_days"] / cleaned["working_days"] * 100
    ).clip(0, 100)
    cleaned["task_completion_rate"] = (
        cleaned["task_completed"] / cleaned["task_assigned"] * 100
    ).clip(0, 100)
    cleaned["target_achievement"] = cleaned["target_achievement"].clip(0, 150)
    cleaned["quality_score"] = cleaned["quality_score"].clip(0, 100)

    outlier_counts: dict[str, int] = {}
    for feature in CLUSTER_FEATURES:
        lower, upper = _iqr_bounds(cleaned[feature])
        mask = (cleaned[feature] < lower) | (cleaned[feature] > upper)
        outlier_counts[feature] = int(mask.sum())
        # Winsorization menjaga jumlah data sambil membatasi pengaruh nilai ekstrem.
        cleaned[feature] = cleaned[feature].clip(lower=lower, upper=upper)

    if len(cleaned) < 3:
        raise ValueError("Data hasil preprocessing terlalu sedikit untuk clustering.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(cleaned[CLUSTER_FEATURES])
    comparison = pd.DataFrame({
        "Tahap": ["Sebelum preprocessing", "Sesudah preprocessing"],
        "Jumlah Baris": [before_rows, len(cleaned)],
        "Missing Values": [missing_before, int(cleaned.isna().sum().sum())],
        "Duplikat": [duplicate_count, int(cleaned.duplicated().sum())],
    })
    report = {
        "rows_before": before_rows,
        "rows_after": len(cleaned),
        "missing_before": missing_before,
        "duplicates_removed": duplicate_count,
        "features": CLUSTER_FEATURES,
        "scaling": "StandardScaler",
    }
    return PreprocessResult(
        cleaned_data=cleaned,
        scaled_features=scaled,
        scaler=scaler,
        report=report,
        comparison=comparison,
        outlier_counts=pd.Series(outlier_counts, name="Jumlah Outlier"),
    )

