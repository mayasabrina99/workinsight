"""Pengujian pipeline utama WorkInsight."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.clustering import build_label_map, predict_employee, train_kmeans
from modules.dataset import validate_dataset
from modules.evaluation import evaluate_k_range, recommend_k
from modules.preprocessing import CLUSTER_FEATURES, preprocess_data
from scripts.generate_dataset import generate_employee_dataset


def test_generated_dataset_is_valid_and_reproducible() -> None:
    first = generate_employee_dataset(60)
    second = generate_employee_dataset(60)
    pd.testing.assert_frame_equal(first, second)
    assert validate_dataset(first) == []


def test_preprocessing_returns_scaled_four_feature_matrix() -> None:
    data = generate_employee_dataset(60)
    result = preprocess_data(data)
    assert result.scaled_features.shape == (60, 4)
    assert result.report["features"] == CLUSTER_FEATURES
    assert np.allclose(result.scaled_features.mean(axis=0), 0, atol=1e-7)


def test_dynamic_labels_follow_centroid_ranking() -> None:
    centroids = pd.DataFrame(
        [[95, 96, 98, 94], [65, 70, 68, 72], [84, 86, 85, 88]],
        columns=CLUSTER_FEATURES,
        index=[0, 1, 2],
    )
    labels, _ = build_label_map(centroids)
    assert labels[1] == "Produktivitas Rendah"
    assert labels[2] == "Produktivitas Sedang"
    assert labels[0] == "Produktivitas Tinggi"


def test_model_evaluation_and_prediction_use_existing_pipeline() -> None:
    data = generate_employee_dataset(90)
    result = preprocess_data(data)
    evaluation = evaluate_k_range(result.scaled_features, maximum_k=5)
    artifacts = train_kmeans(result, k=3)
    prediction = predict_employee(artifacts, {
        "attendance_rate": 92,
        "task_completion_rate": 90,
        "target_achievement": 91,
        "quality_score": 89,
    })
    assert recommend_k(evaluation) in {2, 3, 4, 5}
    assert prediction["category"] in artifacts.label_map.values()
    assert len(prediction["comparison"]) == 4
