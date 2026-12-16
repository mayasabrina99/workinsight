"""Pemodelan K-Means dan prediksi profil karyawan baru."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .preprocessing import CLUSTER_FEATURES, PreprocessResult


@dataclass
class ModelArtifacts:
    model: KMeans
    scaler: StandardScaler
    pca: PCA
    labeled_data: pd.DataFrame
    scaled_features: np.ndarray
    centroids_original: pd.DataFrame
    label_map: dict[int, str]
    productivity_scores: dict[int, float]
    k: int


def build_label_map(centroids: pd.DataFrame) -> tuple[dict[int, str], dict[int, float]]:
    """Mengurutkan cluster dari rerata centroid, bukan dari nomor cluster."""
    scores = centroids[CLUSTER_FEATURES].mean(axis=1).to_dict()
    ordered = sorted(scores, key=scores.get)
    count = len(ordered)
    if count == 3:
        names = ["Produktivitas Rendah", "Produktivitas Sedang", "Produktivitas Tinggi"]
    else:
        names = [f"Produktivitas Level {index + 1} dari {count}" for index in range(count)]
        names[0] += " (Terendah)"
        names[-1] += " (Tertinggi)"
    return {cluster: names[rank] for rank, cluster in enumerate(ordered)}, scores


def train_kmeans(result: PreprocessResult, k: int = 3) -> ModelArtifacts:
    """Melatih K-Means pada hasil StandardScaler yang telah disiapkan."""
    if not 2 <= k < len(result.cleaned_data):
        raise ValueError("Nilai k harus minimal 2 dan lebih kecil dari jumlah observasi.")

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = model.fit_predict(result.scaled_features)
    centroid_values = result.scaler.inverse_transform(model.cluster_centers_)
    centroids = pd.DataFrame(centroid_values, columns=CLUSTER_FEATURES)
    centroids.index.name = "cluster_id"
    label_map, scores = build_label_map(centroids)

    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(result.scaled_features)
    labeled = result.cleaned_data.copy()
    labeled["cluster_id"] = clusters
    labeled["productivity_category"] = pd.Series(clusters).map(label_map)
    labeled["pca_1"] = coordinates[:, 0]
    labeled["pca_2"] = coordinates[:, 1]

    return ModelArtifacts(
        model=model,
        scaler=result.scaler,
        pca=pca,
        labeled_data=labeled,
        scaled_features=result.scaled_features,
        centroids_original=centroids,
        label_map=label_map,
        productivity_scores=scores,
        k=k,
    )


def predict_employee(
    artifacts: ModelArtifacts, values: dict[str, float]
) -> dict[str, object]:
    """Memprediksi satu profil dengan scaler dan model yang sama tanpa refit."""
    missing = [feature for feature in CLUSTER_FEATURES if feature not in values]
    if missing:
        raise ValueError("Fitur prediksi belum lengkap: " + ", ".join(missing))
    row = pd.DataFrame([[values[f] for f in CLUSTER_FEATURES]], columns=CLUSTER_FEATURES)
    scaled = artifacts.scaler.transform(row)
    cluster_id = int(artifacts.model.predict(scaled)[0])
    centroid = artifacts.centroids_original.loc[cluster_id]
    comparison = pd.DataFrame({
        "Indikator": CLUSTER_FEATURES,
        "Nilai Karyawan": [float(values[f]) for f in CLUSTER_FEATURES],
        "Rata-rata Cluster": [float(centroid[f]) for f in CLUSTER_FEATURES],
    })
    return {
        "cluster_id": cluster_id,
        "category": artifacts.label_map[cluster_id],
        "comparison": comparison,
    }
