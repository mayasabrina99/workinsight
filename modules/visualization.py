"""Komponen visual Plotly yang digunakan lintas halaman."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .preprocessing import CLUSTER_FEATURES

COLORS = ["#EF4444", "#F59E0B", "#22C55E", "#2563EB", "#8B5CF6", "#64748B"]
CATEGORY_COLORS = {
    "Produktivitas Rendah": "#EF4444",
    "Produktivitas Sedang": "#F59E0B",
    "Produktivitas Tinggi": "#22C55E",
}


def cluster_donut(labeled: pd.DataFrame) -> go.Figure:
    counts = labeled["productivity_category"].value_counts().reset_index()
    counts.columns = ["Kategori", "Jumlah"]
    fig = px.pie(
        counts, values="Jumlah", names="Kategori", hole=0.62,
        color="Kategori", color_discrete_map=CATEGORY_COLORS,
        color_discrete_sequence=COLORS,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return polish(fig, 350)


def pca_scatter(labeled: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        labeled,
        x="pca_1",
        y="pca_2",
        color="productivity_category",
        hover_name="employee_name",
        hover_data={"department": True, "cluster_id": True, "pca_1": ":.2f", "pca_2": ":.2f"},
        labels={"pca_1": "Komponen Utama 1", "pca_2": "Komponen Utama 2", "productivity_category": "Kategori"},
        color_discrete_map=CATEGORY_COLORS,
        color_discrete_sequence=COLORS,
    )
    fig.update_traces(marker={"size": 9, "opacity": 0.78, "line": {"width": 0.5, "color": "white"}})
    return polish(fig, 470)


def cluster_radar(centroids: pd.DataFrame, label_map: dict[int, str]) -> go.Figure:
    labels = ["Kehadiran", "Penyelesaian Tugas", "Pencapaian Target", "Kualitas"]
    fig = go.Figure()
    for index, cluster_id in enumerate(centroids.index):
        values = centroids.loc[cluster_id, CLUSTER_FEATURES].tolist()
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]], theta=labels + [labels[0]], fill="toself",
            name=label_map[int(cluster_id)],
            line_color=CATEGORY_COLORS.get(label_map[int(cluster_id)], COLORS[index % len(COLORS)]),
            opacity=0.72,
        ))
    fig.update_layout(polar={"radialaxis": {"visible": True, "range": [0, 110]}}, showlegend=True)
    return polish(fig, 480)


def evaluation_lines(evaluation: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=evaluation["k"], y=evaluation["silhouette_score"], mode="lines+markers", name="Silhouette", line={"color": "#2563EB", "width": 3}))
    fig.add_trace(go.Scatter(x=evaluation["k"], y=evaluation["davies_bouldin_index"], mode="lines+markers", name="Davies-Bouldin", line={"color": "#EF4444", "width": 3}, yaxis="y2"))
    fig.update_layout(yaxis={"title": "Silhouette (lebih tinggi lebih baik)"}, yaxis2={"title": "DBI (lebih rendah lebih baik)", "overlaying": "y", "side": "right"}, xaxis={"title": "Jumlah cluster (k)", "dtick": 1})
    return polish(fig, 400)


def polish(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 28, "r": 28, "t": 32, "b": 28},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#24324A"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    return fig
