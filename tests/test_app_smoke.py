"""Smoke test untuk memastikan seluruh halaman Streamlit dapat dirender."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    "Overview",
    "Dataset",
    "Exploratory Data Analysis",
    "Preprocessing",
    "K-Means Modeling",
    "Model Evaluation",
    "Employee Clustering",
    "Productivity Analysis",
    "About",
]


def test_all_pages_render_without_exception() -> None:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.exception
    navigation = app.sidebar.radio[0]
    for page in PAGES[1:]:
        navigation.set_value(page)
        app.run()
        assert not app.exception, f"Halaman {page} menghasilkan exception."
