"""Ringkasan analisis eksploratif yang dapat diuji terpisah dari UI."""

from __future__ import annotations

import pandas as pd

from .preprocessing import CLUSTER_FEATURES


def department_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("department", as_index=False)
        .agg(
            jumlah_karyawan=("employee_id", "count"),
            kehadiran_rata_rata=("attendance_rate", "mean"),
            penyelesaian_tugas_rata_rata=("task_completion_rate", "mean"),
            pencapaian_target_rata_rata=("target_achievement", "mean"),
            kualitas_rata_rata=("quality_score", "mean"),
        )
        .sort_values("jumlah_karyawan", ascending=False)
    )


def feature_correlation(df: pd.DataFrame) -> pd.DataFrame:
    return df[CLUSTER_FEATURES + ["working_hours", "overtime_hours", "late_days"]].corr()
