"""Membuat dataset simulasi WorkInsight yang dapat direproduksi."""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
EMPLOYEE_COUNT = 300

FIRST_NAMES = [
    "Aditya", "Alya", "Amelia", "Andika", "Anisa", "Ardi", "Aulia", "Bagas",
    "Bima", "Citra", "Daffa", "Dewi", "Dimas", "Fajar", "Farah", "Gita",
    "Hana", "Indra", "Intan", "Kevin", "Laras", "Maya", "Nadia", "Nanda",
    "Putri", "Raka", "Rani", "Rizky", "Salsa", "Yoga",
]
LAST_NAMES = [
    "Adiwijaya", "Anjani", "Darmawan", "Firmansyah", "Gunawan", "Halim",
    "Hartono", "Kusuma", "Lestari", "Mahendra", "Maulana", "Nugraha",
    "Permata", "Pratama", "Purnama", "Rahmawati", "Ramadhan", "Santoso",
    "Saputra", "Sari", "Setiawan", "Utami", "Wijaya", "Wulandari",
]
DEPARTMENTS = [
    "Customer Service", "Finance", "Human Resources", "Information Technology",
    "Marketing", "Operations",
]


def _synthetic_names(count: int) -> list[str]:
    """Menghasilkan nama fiktif unik tanpa mengambil data personal."""
    names = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]
    if count > len(names):
        raise ValueError("Kombinasi nama fiktif tidak mencukupi.")
    rng = np.random.default_rng(SEED)
    return list(rng.choice(names, size=count, replace=False))


def generate_employee_dataset(count: int = EMPLOYEE_COUNT) -> pd.DataFrame:
    """Membuat data kinerja sintetis dengan tiga profil produktivitas laten."""
    if count < 30:
        raise ValueError("Dataset simulasi minimal berisi 30 baris.")

    rng = np.random.default_rng(SEED)
    latent_group = rng.choice([0, 1, 2], size=count, p=[0.25, 0.50, 0.25])
    centers = {
        0: {"attendance": 78, "completion": 72, "target": 70, "quality": 72},
        1: {"attendance": 89, "completion": 86, "target": 85, "quality": 84},
        2: {"attendance": 97, "completion": 96, "target": 97, "quality": 94},
    }

    working_days = rng.integers(20, 25, size=count)
    attendance_ideal = np.array([
        rng.normal(centers[group]["attendance"], 4.0) for group in latent_group
    ])
    attendance_ideal = np.clip(attendance_ideal, 55, 100)
    attendance_days = np.rint(working_days * attendance_ideal / 100).astype(int)
    attendance_days = np.minimum(attendance_days, working_days)
    attendance_rate = attendance_days / working_days * 100

    task_assigned = rng.integers(18, 46, size=count)
    completion_ideal = np.array([
        rng.normal(centers[group]["completion"], 5.0) for group in latent_group
    ])
    completion_ideal = np.clip(completion_ideal, 45, 100)
    task_completed = np.rint(task_assigned * completion_ideal / 100).astype(int)
    task_completed = np.minimum(task_completed, task_assigned)
    task_completion_rate = task_completed / task_assigned * 100

    target_achievement = np.array([
        rng.normal(centers[group]["target"], 6.0) for group in latent_group
    ])
    target_achievement = np.clip(target_achievement, 45, 110)
    quality_score = np.array([
        rng.normal(centers[group]["quality"], 4.5) for group in latent_group
    ])
    quality_score = np.clip(quality_score, 50, 100)

    # Jam kerja dan lembur hanya menjadi konteks deskriptif, bukan fitur clustering.
    working_hours = np.clip(rng.normal(7.8, 0.55, size=count), 6.0, 9.5)
    overtime_hours = np.clip(rng.gamma(shape=2.0, scale=3.2, size=count), 0, 28)
    late_days = np.array([
        rng.integers(0, max(2, int((100 - rate) / 5) + 2))
        for rate in attendance_rate
    ])
    late_days = np.minimum(late_days, attendance_days)

    data = pd.DataFrame({
        "employee_id": [f"EMP{i:04d}" for i in range(1, count + 1)],
        "employee_name": _synthetic_names(count),
        "department": rng.choice(DEPARTMENTS, size=count),
        "working_days": working_days,
        "attendance_days": attendance_days,
        "attendance_rate": np.round(attendance_rate, 2),
        "working_hours": np.round(working_hours, 2),
        "task_assigned": task_assigned,
        "task_completed": task_completed,
        "task_completion_rate": np.round(task_completion_rate, 2),
        "target_achievement": np.round(target_achievement, 2),
        "quality_score": np.round(quality_score, 2),
        "overtime_hours": np.round(overtime_hours, 2),
        "late_days": late_days,
    })
    return data


def main() -> None:
    output_path = Path(__file__).resolve().parents[1] / "data" / "employee_productivity.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_employee_dataset()
    dataset.to_csv(output_path, index=False)
    print(f"Dataset tersimpan: {output_path} ({len(dataset)} baris)")


if __name__ == "__main__":
    main()

