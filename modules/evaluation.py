"""Evaluasi unsupervised dan pemilihan nilai k yang transparan."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_k_range(scaled_features, minimum_k: int = 2, maximum_k: int = 10) -> pd.DataFrame:
    """Menghitung metrik clustering untuk setiap kandidat k."""
    upper = min(maximum_k, len(scaled_features) - 1)
    if upper < minimum_k:
        raise ValueError("Jumlah observasi tidak cukup untuk mengevaluasi clustering.")

    rows: list[dict[str, float | int]] = []
    for k in range(minimum_k, upper + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled_features)
        rows.append({
            "k": k,
            "silhouette_score": silhouette_score(scaled_features, labels),
            "davies_bouldin_index": davies_bouldin_score(scaled_features, labels),
            "calinski_harabasz_score": calinski_harabasz_score(scaled_features, labels),
            "inertia": model.inertia_,
        })
    return pd.DataFrame(rows)


def recommend_k(evaluation: pd.DataFrame) -> int:
    """Rekomendasi objektif: kandidat dengan silhouette score tertinggi."""
    if evaluation.empty:
        raise ValueError("Tabel evaluasi kosong.")
    return int(evaluation.loc[evaluation["silhouette_score"].idxmax(), "k"])


def metrics_for_k(evaluation: pd.DataFrame, k: int) -> dict[str, float]:
    row = evaluation.loc[evaluation["k"] == k]
    if row.empty:
        raise ValueError(f"Metrik untuk k={k} tidak tersedia.")
    return {key: float(row.iloc[0][key]) for key in [
        "silhouette_score", "davies_bouldin_index",
        "calinski_harabasz_score", "inertia",
    ]}
