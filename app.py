"""Aplikasi utama WorkInsight."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

from modules.clustering import ModelArtifacts, predict_employee, train_kmeans
from modules.dataset import ATTRIBUTE_DESCRIPTIONS, dataset_fingerprint, load_dataset, validate_dataset
from modules.eda import department_summary, feature_correlation
from modules.evaluation import evaluate_k_range, metrics_for_k, recommend_k
from modules.preprocessing import CLUSTER_FEATURES, PreprocessResult, preprocess_data
from modules.visualization import cluster_donut, cluster_radar, evaluation_lines, pca_scatter, polish

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "employee_productivity.csv"

st.set_page_config(
    page_title="WorkInsight | Analisis Produktivitas",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_data(show_spinner=False)
def cached_default_data(path: str) -> pd.DataFrame:
    return load_dataset(path)


def inject_style() -> None:
    css = (BASE_DIR / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def reset_pipeline() -> None:
    for key in ["preprocess_result", "evaluation", "artifacts", "active_k"]:
        st.session_state.pop(key, None)


def install_dataset(df: pd.DataFrame, source: str) -> None:
    errors = validate_dataset(df)
    if errors:
        raise ValueError(" ".join(errors))
    fingerprint = dataset_fingerprint(df)
    if fingerprint != st.session_state.get("dataset_hash"):
        st.session_state.dataset = df.copy()
        st.session_state.dataset_hash = fingerprint
        st.session_state.dataset_source = source
        reset_pipeline()


def ensure_pipeline() -> tuple[PreprocessResult, pd.DataFrame, ModelArtifacts]:
    if "preprocess_result" not in st.session_state:
        st.session_state.preprocess_result = preprocess_data(st.session_state.dataset)
    result = st.session_state.preprocess_result
    if "evaluation" not in st.session_state:
        st.session_state.evaluation = evaluate_k_range(result.scaled_features)
    evaluation = st.session_state.evaluation
    if "artifacts" not in st.session_state:
        st.session_state.active_k = 3
        st.session_state.artifacts = train_kmeans(result, 3)
    return result, evaluation, st.session_state.artifacts


def page_heading(kicker: str, title: str, lead: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{kicker}</div><h2 class="page-title">{title}</h2>'
        f'<p class="page-lead">{lead}</p>',
        unsafe_allow_html=True,
    )


def format_feature(feature: str) -> str:
    return {
        "attendance_rate": "Tingkat Kehadiran",
        "task_completion_rate": "Penyelesaian Tugas",
        "target_achievement": "Pencapaian Target",
        "quality_score": "Skor Kualitas",
    }.get(feature, feature.replace("_", " ").title())


inject_style()
if "dataset" not in st.session_state:
    install_dataset(cached_default_data(str(DATA_PATH)), "Dataset simulasi bawaan")

with st.sidebar:
    st.image(str(BASE_DIR / "assets" / "logo.svg"), width=58)
    st.markdown("### WorkInsight")
    st.caption("Employee Productivity Intelligence")
    st.divider()
    page = st.radio(
        "Navigasi",
        [
            "Overview", "Dataset", "Exploratory Data Analysis", "Preprocessing",
            "K-Means Modeling", "Model Evaluation", "Employee Clustering",
            "Productivity Analysis", "About",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Sumber aktif: {st.session_state.dataset_source}")
    st.caption(f"{len(st.session_state.dataset):,} observasi • {len(st.session_state.dataset.columns)} atribut")

st.markdown(
    '<div class="wi-header"><div class="wi-mark">WI</div><div>'
    '<h1>WorkInsight</h1><p>Employee Productivity Analysis & Clustering System</p>'
    '</div></div>',
    unsafe_allow_html=True,
)

result, evaluation, artifacts = ensure_pipeline()
metrics = metrics_for_k(evaluation, artifacts.k)

if page == "Overview":
    page_heading(
        "Executive dashboard", "Ringkasan Produktivitas Karyawan",
        "Potret organisasi berbasis empat indikator kinerja yang seimbang. Jam kerja dan lembur hanya ditampilkan sebagai konteks, bukan penentu produktivitas.",
    )
    departments = sorted(artifacts.labeled_data["department"].unique())
    categories = sorted(artifacts.labeled_data["productivity_category"].unique())
    filter_left, filter_right = st.columns(2)
    selected_departments = filter_left.multiselect("Filter departemen", departments, default=departments)
    selected_categories = filter_right.multiselect("Filter cluster", categories, default=categories)
    dashboard_data = artifacts.labeled_data[
        artifacts.labeled_data["department"].isin(selected_departments)
        & artifacts.labeled_data["productivity_category"].isin(selected_categories)
    ]
    if dashboard_data.empty:
        st.warning("Kombinasi filter tidak menghasilkan data. Pilih setidaknya satu departemen dan cluster.")
        dashboard_data = artifacts.labeled_data

    highest_cluster_id = max(artifacts.productivity_scores, key=artifacts.productivity_scores.get)
    highest_category = artifacts.label_map[highest_cluster_id]
    high_count = int((dashboard_data["productivity_category"] == highest_category).sum())
    row_one = st.columns(3)
    row_one[0].metric("Total Employees", f"{len(dashboard_data):,}")
    row_one[1].metric("Average Attendance", f"{dashboard_data['attendance_rate'].mean():.1f}%")
    row_one[2].metric("Average Task Completion", f"{dashboard_data['task_completion_rate'].mean():.1f}%")
    row_two = st.columns(3)
    row_two[0].metric("Average Target Achievement", f"{dashboard_data['target_achievement'].mean():.1f}%")
    row_two[1].metric("High Productivity Cluster", f"{high_count:,}", help=highest_category)
    row_two[2].metric("Silhouette Score", f"{metrics['silhouette_score']:.3f}")

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.subheader("Distribusi Segmen Produktivitas")
        st.plotly_chart(cluster_donut(dashboard_data), width="stretch")
        st.caption("Donut chart menunjukkan proporsi cluster pada kombinasi filter aktif.")
    with right:
        st.subheader("Indikator Produktivitas per Departemen")
        dept = dashboard_data.groupby("department", as_index=False)[CLUSTER_FEATURES].mean()
        dept_long = dept.melt(id_vars="department", var_name="Indikator", value_name="Rata-rata")
        dept_long["Indikator"] = dept_long["Indikator"].map(format_feature)
        fig = px.bar(dept_long, x="department", y="Rata-rata", color="Indikator", barmode="group", labels={"department": "Departemen"})
        fig.update_xaxes(tickangle=-20)
        st.plotly_chart(polish(fig, 350), width="stretch")
        st.caption("Perbandingan dihitung langsung dari empat indikator utama pada data yang telah difilter.")

    scatter_col, target_col = st.columns([1.2, 1], gap="large")
    with scatter_col:
        st.subheader("Peta Cluster PCA")
        st.plotly_chart(pca_scatter(dashboard_data), width="stretch")
        st.caption("PCA merangkum empat fitur menjadi dua dimensi untuk visualisasi; model tetap dilatih pada empat fitur asli.")
    with target_col:
        st.subheader("Rata-rata Pencapaian Target")
        target_summary = dashboard_data.groupby("department", as_index=False)["target_achievement"].mean().sort_values("target_achievement")
        fig = px.bar(target_summary, x="target_achievement", y="department", orientation="h", color="target_achievement", color_continuous_scale=["#DBEAFE", "#2563EB"], labels={"target_achievement": "Rata-rata Target (%)", "department": "Departemen"})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(polish(fig, 470), width="stretch")
        st.caption("Grafik membandingkan pencapaian target rata-rata antar departemen pada filter aktif.")

    st.subheader("Karakteristik Setiap Cluster")
    cluster_summary = dashboard_data.groupby("productivity_category", as_index=False).agg(
        jumlah_karyawan=("employee_id", "count"),
        attendance_rate=("attendance_rate", "mean"),
        task_completion_rate=("task_completion_rate", "mean"),
        target_achievement=("target_achievement", "mean"),
        quality_score=("quality_score", "mean"),
    ).round(2)
    cluster_summary.columns = ["Kategori", "Jumlah Karyawan", "Kehadiran", "Penyelesaian Tugas", "Pencapaian Target", "Kualitas"]
    st.dataframe(cluster_summary, hide_index=True, width="stretch")

    top_category = dashboard_data["productivity_category"].value_counts().idxmax()
    st.markdown(
        f'<div class="insight-card"><strong>Insight utama.</strong> Segmen terbesar saat ini adalah '
        f'<strong>{top_category}</strong>. Hasil ini bersifat eksploratif dan relatif terhadap dataset aktif, bukan keputusan evaluasi SDM otomatis.</div>',
        unsafe_allow_html=True,
    )

elif page == "Dataset":
    page_heading(
        "Data management", "Dataset Karyawan",
        "Gunakan dataset simulasi yang dapat direproduksi atau unggah CSV dengan struktur yang sama. Model otomatis direset setiap kali dataset berubah.",
    )
    with st.container(border=True):
        upload = st.file_uploader("Unggah dataset CSV", type=["csv"], help="Kolom wajib mengikuti kamus data di bawah.")
        u1, u2 = st.columns([1, 1])
        if u1.button("Gunakan file yang diunggah", type="primary", disabled=upload is None, width="stretch"):
            try:
                incoming = pd.read_csv(BytesIO(upload.getvalue()))
                install_dataset(incoming, upload.name)
                st.success("Dataset valid dan berhasil diaktifkan. Pipeline model telah direset.")
                st.rerun()
            except Exception as exc:
                st.error(f"Dataset belum dapat digunakan: {exc}")
        if u2.button("Kembalikan dataset simulasi", width="stretch"):
            install_dataset(cached_default_data(str(DATA_PATH)), "Dataset simulasi bawaan")
            st.success("Dataset simulasi telah diaktifkan.")
            st.rerun()

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Baris", f"{len(st.session_state.dataset):,}")
    d2.metric("Kolom", len(st.session_state.dataset.columns))
    d3.metric("Missing Value", int(st.session_state.dataset.isna().sum().sum()))
    d4.metric("Duplikat", int(st.session_state.dataset.duplicated().sum()))
    tab1, tab2, tab3 = st.tabs(["Pratinjau", "Statistik", "Kamus Data"])
    with tab1:
        st.dataframe(st.session_state.dataset, width="stretch", hide_index=True, height=420)
    with tab2:
        st.dataframe(st.session_state.dataset.describe(include="all").T, width="stretch")
    with tab3:
        dictionary = pd.DataFrame({"Atribut": ATTRIBUTE_DESCRIPTIONS.keys(), "Deskripsi": ATTRIBUTE_DESCRIPTIONS.values()})
        dictionary["Tipe Data"] = dictionary["Atribut"].map(st.session_state.dataset.dtypes.astype(str))
        st.dataframe(dictionary, width="stretch", hide_index=True)
    st.download_button(
        "Unduh dataset aktif", st.session_state.dataset.to_csv(index=False).encode("utf-8"),
        "workinsight_dataset.csv", "text/csv",
    )

elif page == "Exploratory Data Analysis":
    page_heading(
        "Data exploration", "Exploratory Data Analysis",
        "Eksplorasi distribusi, variasi antardepartemen, hubungan indikator, dan korelasi untuk memahami data sebelum pemodelan.",
    )
    with st.expander("Lihat statistik deskriptif", expanded=False):
        st.dataframe(result.cleaned_data.describe().T.round(2), width="stretch")
    feature = st.selectbox("Pilih indikator numerik", result.cleaned_data.select_dtypes("number").columns.tolist(), format_func=format_feature)
    left, right = st.columns(2, gap="large")
    with left:
        fig = px.histogram(result.cleaned_data, x=feature, color="department", nbins=25, marginal="rug", labels={feature: format_feature(feature), "department": "Departemen"})
        st.plotly_chart(polish(fig, 390), width="stretch")
        st.caption("Histogram memperlihatkan bentuk distribusi dan konsentrasi nilai untuk indikator yang dipilih.")
    with right:
        fig = px.box(result.cleaned_data, x="department", y=feature, color="department", labels={feature: format_feature(feature), "department": "Departemen"})
        fig.update_xaxes(tickangle=-25)
        fig.update_layout(showlegend=False)
        st.plotly_chart(polish(fig, 390), width="stretch")
        st.caption("Boxplot membantu mengenali median, variasi, dan kemungkinan nilai ekstrem pada setiap departemen.")

    distribution_col, relation_one = st.columns(2, gap="large")
    with distribution_col:
        st.subheader("Distribusi Karyawan per Departemen")
        department_counts = result.cleaned_data["department"].value_counts().reset_index()
        department_counts.columns = ["Departemen", "Jumlah Karyawan"]
        fig = px.bar(department_counts, x="Departemen", y="Jumlah Karyawan", color="Jumlah Karyawan", color_continuous_scale=["#DBEAFE", "#2563EB"])
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(tickangle=-25)
        st.plotly_chart(polish(fig, 370), width="stretch")
        st.caption("Distribusi departemen membantu memeriksa apakah komposisi dataset terlalu berat pada satu kelompok organisasi.")
    with relation_one:
        st.subheader("Kehadiran & Penyelesaian Tugas")
        fig = px.scatter(result.cleaned_data, x="attendance_rate", y="task_completion_rate", color="department", trendline=None, hover_name="employee_name", labels={"attendance_rate": "Kehadiran (%)", "task_completion_rate": "Penyelesaian Tugas (%)", "department": "Departemen"})
        st.plotly_chart(polish(fig, 370), width="stretch")
        st.caption("Pola sebaran memperlihatkan hubungan kedua indikator tanpa menyimpulkan sebab-akibat.")

    st.subheader("Pencapaian Target & Kualitas Pekerjaan")
    fig = px.scatter(result.cleaned_data, x="target_achievement", y="quality_score", color="department", size="task_completion_rate", hover_name="employee_name", labels={"target_achievement": "Pencapaian Target (%)", "quality_score": "Kualitas (0–100)", "department": "Departemen", "task_completion_rate": "Penyelesaian Tugas"})
    st.plotly_chart(polish(fig, 430), width="stretch")
    st.caption("Ukuran titik mewakili tingkat penyelesaian tugas, sehingga target, kualitas, dan output dapat dibaca bersama.")

    st.subheader("Korelasi Antarindikator")
    fig_heat, axis = plt.subplots(figsize=(10, 4.8))
    sns.heatmap(feature_correlation(result.cleaned_data), cmap="Blues", annot=True, fmt=".2f", linewidths=.5, ax=axis)
    axis.set_title("Matriks Korelasi Pearson")
    plt.tight_layout()
    st.pyplot(fig_heat, width="stretch")
    st.caption("Korelasi menunjukkan keterkaitan statistik, bukan hubungan sebab-akibat. Jam kerja dan lembur sengaja tidak menjadi fitur clustering.")
    plt.close(fig_heat)
    st.subheader("Ringkasan per Departemen")
    st.dataframe(department_summary(result.cleaned_data).round(2), width="stretch", hide_index=True)

elif page == "Preprocessing":
    page_heading(
        "Data preparation", "Preprocessing yang Transparan",
        "Setiap tahap ditampilkan agar transformasi data dapat ditelusuri dan direplikasi.",
    )
    steps = [
        ("1", "Validasi", "Memeriksa struktur, tipe, rentang, dan konsistensi kolom."),
        ("2", "Pembersihan", "Menghapus duplikat dan mengisi numerik kosong dengan median."),
        ("3", "Outlier", "Winsorization IQR membatasi pengaruh nilai ekstrem tanpa membuang baris."),
        ("4", "Standardisasi", "StandardScaler menyetarakan skala empat fitur clustering."),
    ]
    cols = st.columns(4)
    for col, (number, title, text_value) in zip(cols, steps):
        col.markdown(f'<div class="step"><div class="step-number">{number}</div><h4>{title}</h4><p>{text_value}</p></div>', unsafe_allow_html=True)
    st.write("")
    p1, p2 = st.columns([1, 1.2], gap="large")
    with p1:
        st.subheader("Sebelum & Sesudah")
        st.dataframe(result.comparison, hide_index=True, width="stretch")
        st.subheader("Outlier Terdeteksi")
        outliers = result.outlier_counts.rename_axis("Fitur").reset_index()
        outliers["Fitur"] = outliers["Fitur"].map(format_feature)
        st.dataframe(outliers, hide_index=True, width="stretch")
    with p2:
        st.subheader("Contoh Hasil Standardisasi")
        scaled_preview = pd.DataFrame(result.scaled_features, columns=[format_feature(f) for f in CLUSTER_FEATURES]).head(12)
        st.dataframe(scaled_preview.style.format("{:.3f}"), width="stretch")
        st.info("Empat indikator dipilih untuk menyeimbangkan kehadiran, output, pencapaian, dan kualitas. Working hours serta overtime tidak dipakai sebagai proksi produktivitas.")

elif page == "K-Means Modeling":
    page_heading(
        "Unsupervised learning", "Pemodelan K-Means",
        "Bandingkan kandidat k, gunakan rekomendasi silhouette score, lalu latih model secara interaktif dengan konfigurasi yang dapat direproduksi.",
    )
    recommended = recommend_k(evaluation)
    m1, m2, m3 = st.columns(3)
    m1.metric("Model Aktif", f"k = {artifacts.k}")
    m2.metric("Rekomendasi Silhouette", f"k = {recommended}")
    m3.metric("Konfigurasi", "random_state 42")
    curve_left, curve_right = st.columns(2, gap="large")
    with curve_left:
        st.subheader("Silhouette & Davies-Bouldin")
        st.plotly_chart(evaluation_lines(evaluation), width="stretch")
    with curve_right:
        st.subheader("Elbow Method")
        elbow = px.line(evaluation, x="k", y="inertia", markers=True, labels={"k": "Jumlah Cluster (k)", "inertia": "Inertia / WCSS"})
        elbow.update_traces(line={"color": "#2563EB", "width": 3}, marker={"size": 9})
        elbow.update_xaxes(dtick=1)
        st.plotly_chart(polish(elbow, 400), width="stretch")
    selected_k = st.slider("Pilih jumlah cluster (k)", int(evaluation["k"].min()), int(evaluation["k"].max()), int(artifacts.k))
    if st.button("Latih model dengan k terpilih", type="primary"):
        with st.spinner("Melatih K-Means..."):
            st.session_state.artifacts = train_kmeans(result, selected_k)
            st.session_state.active_k = selected_k
        st.success(f"Model berhasil dilatih dengan k={selected_k}.")
        st.rerun()
    st.caption("Rekomendasi otomatis memilih silhouette score tertinggi. Anda tetap dapat memilih k lain untuk kebutuhan eksplorasi.")
    st.subheader("Centroid pada Skala Asli")
    centroid_view = artifacts.centroids_original.copy().round(2)
    centroid_view.insert(0, "Kategori", [artifacts.label_map[int(i)] for i in centroid_view.index])
    centroid_view.columns = ["Kategori"] + [format_feature(f) for f in CLUSTER_FEATURES]
    st.dataframe(centroid_view, width="stretch")
    st.plotly_chart(pca_scatter(artifacts.labeled_data), width="stretch")
    model_buffer = BytesIO()
    joblib.dump({
        "model": artifacts.model,
        "scaler": artifacts.scaler,
        "pca": artifacts.pca,
        "features": CLUSTER_FEATURES,
        "label_map": artifacts.label_map,
    }, model_buffer)
    st.download_button(
        "Unduh artefak model (.joblib)", model_buffer.getvalue(),
        f"workinsight_kmeans_k{artifacts.k}.joblib", "application/octet-stream",
        help="Berisi model, scaler, PCA visualisasi, daftar fitur, dan pemetaan label.",
    )

elif page == "Model Evaluation":
    page_heading(
        "Model diagnostics", "Evaluasi Model Clustering",
        "Karena model bersifat unsupervised, evaluasi menggunakan metrik internal—bukan accuracy, precision, recall, atau confusion matrix.",
    )
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Silhouette", f"{metrics['silhouette_score']:.3f}", help="Lebih tinggi dan mendekati 1 lebih baik.")
    e2.metric("Davies-Bouldin", f"{metrics['davies_bouldin_index']:.3f}", help="Lebih rendah lebih baik.")
    e3.metric("Calinski-Harabasz", f"{metrics['calinski_harabasz_score']:.1f}", help="Lebih tinggi mengindikasikan separasi yang lebih baik.")
    e4.metric("Inertia", f"{metrics['inertia']:.1f}", help="Digunakan untuk membaca pola elbow, bukan dinilai sendiri.")
    st.plotly_chart(evaluation_lines(evaluation), width="stretch")
    display_eval = evaluation.rename(columns={
        "k": "Jumlah Cluster", "silhouette_score": "Silhouette Score",
        "davies_bouldin_index": "Davies-Bouldin Index",
        "calinski_harabasz_score": "Calinski-Harabasz Score", "inertia": "Inertia",
    }).round(4)
    st.dataframe(display_eval, hide_index=True, width="stretch")
    best = recommend_k(evaluation)
    st.markdown(f'<div class="insight-card"><strong>Interpretasi.</strong> Berdasarkan silhouette score tertinggi, kandidat yang disarankan adalah <strong>k={best}</strong>. Evaluasi akhir tetap perlu mempertimbangkan kemudahan interpretasi dan tujuan analisis.</div>', unsafe_allow_html=True)

elif page == "Employee Clustering":
    page_heading(
        "Cluster explorer", "Segmentasi Karyawan",
        "Telusuri anggota setiap cluster dan bandingkan profil rata-ratanya. Kategori dibentuk dari urutan skor centroid, bukan nomor cluster K-Means.",
    )
    f1, f2, f3 = st.columns([1.2, 1, 1])
    query = f1.text_input("Cari nama atau ID karyawan", placeholder="Contoh: EMP0001")
    categories = sorted(artifacts.labeled_data["productivity_category"].unique())
    selected = f2.multiselect("Filter kategori", categories, default=categories)
    cluster_departments = sorted(artifacts.labeled_data["department"].unique())
    selected_cluster_departments = f3.multiselect("Filter departemen", cluster_departments, default=cluster_departments)
    filtered = artifacts.labeled_data[
        artifacts.labeled_data["productivity_category"].isin(selected)
        & artifacts.labeled_data["department"].isin(selected_cluster_departments)
    ]
    if query:
        mask = filtered["employee_name"].str.contains(query, case=False, na=False) | filtered["employee_id"].str.contains(query, case=False, na=False)
        filtered = filtered[mask]
    show_columns = ["employee_id", "employee_name", "department", *CLUSTER_FEATURES, "cluster_id", "productivity_category"]
    st.dataframe(filtered[show_columns], hide_index=True, width="stretch", height=430)
    st.download_button("Unduh hasil clustering", artifacts.labeled_data[show_columns].to_csv(index=False).encode("utf-8"), "workinsight_clustering.csv", "text/csv")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.plotly_chart(pca_scatter(artifacts.labeled_data), width="stretch")
    with c2:
        st.plotly_chart(cluster_radar(artifacts.centroids_original, artifacts.label_map), width="stretch")
    st.subheader("Rata-rata Indikator Setiap Cluster")
    cluster_averages = artifacts.labeled_data.groupby(
        ["cluster_id", "productivity_category"], as_index=False
    )[CLUSTER_FEATURES].mean().round(2)
    cluster_averages.columns = [
        "Cluster", "Kategori", "Kehadiran", "Penyelesaian Tugas",
        "Pencapaian Target", "Kualitas",
    ]
    st.dataframe(cluster_averages, hide_index=True, width="stretch")
    st.warning("Kategori produktivitas bersifat relatif terhadap data aktif dan ditujukan untuk analisis pendidikan. Jangan menggunakannya sebagai satu-satunya dasar keputusan SDM.")

elif page == "Productivity Analysis":
    page_heading(
        "Individual simulation", "Analisis Profil Karyawan Baru",
        "Masukkan empat indikator untuk mengestimasi cluster menggunakan scaler dan model aktif yang sama—tanpa melatih ulang model.",
    )
    with st.form("prediction_form"):
        p1, p2 = st.columns(2)
        attendance = p1.number_input("Tingkat Kehadiran (%)", 0.0, 100.0, 90.0, 0.5)
        completion = p2.number_input("Penyelesaian Tugas (%)", 0.0, 100.0, 88.0, 0.5)
        target = p1.number_input("Pencapaian Target (%)", 0.0, 150.0, 85.0, 0.5)
        quality = p2.number_input("Skor Kualitas (0–100)", 0.0, 100.0, 86.0, 0.5)
        submitted = st.form_submit_button("Analisis profil", type="primary", width="stretch")
    if submitted:
        values = {
            "attendance_rate": attendance, "task_completion_rate": completion,
            "target_achievement": target, "quality_score": quality,
        }
        prediction = predict_employee(artifacts, values)
        st.success(f"Profil paling dekat dengan: **{prediction['category']}**")
        comparison = prediction["comparison"].copy()
        comparison["Indikator"] = comparison["Indikator"].map(format_feature)
        st.dataframe(comparison.style.format({"Nilai Karyawan": "{:.2f}", "Rata-rata Cluster": "{:.2f}"}), hide_index=True, width="stretch")
        gaps = prediction["comparison"].assign(Selisih=lambda frame: frame["Nilai Karyawan"] - frame["Rata-rata Cluster"])
        weakest = gaps.sort_values("Selisih").iloc[0]
        st.markdown(f'<div class="insight-card"><strong>Arah pengembangan edukatif.</strong> Indikator yang paling jauh di bawah profil cluster adalah <strong>{format_feature(weakest["Indikator"])}</strong>. Gunakan hasil ini sebagai bahan diskusi pengembangan, bukan keputusan otomatis.</div>', unsafe_allow_html=True)

else:
    page_heading(
        "Project profile", "Tentang WorkInsight",
        "Proyek analisis data dan machine learning untuk mempelajari segmentasi produktivitas karyawan secara terukur, transparan, dan bertanggung jawab.",
    )
    a1, a2 = st.columns([1.25, 1], gap="large")
    with a1:
        st.subheader("Latar Belakang")
        st.write("WorkInsight membantu mengeksplorasi pola kinerja melalui kombinasi tingkat kehadiran, penyelesaian tugas, pencapaian target, dan kualitas kerja. Aplikasi ini menghindari asumsi bahwa jam kerja panjang atau lembur selalu berarti lebih produktif.")
        st.subheader("Rumusan Masalah")
        st.write("Bagaimana menyiapkan data kinerja, menentukan jumlah cluster yang layak, mengelompokkan profil produktivitas tanpa label awal, serta menyajikan hasilnya dengan cara yang mudah dipahami dan tidak menyesatkan?")
        st.subheader("Tujuan Proyek")
        st.markdown("- Menerapkan alur machine learning dari data sampai evaluasi.\n- Mengidentifikasi pola relatif melalui K-Means.\n- Menyediakan dashboard analitik yang interaktif dan transparan.\n- Menjadi bahan pembelajaran dan portofolio akademik.")
        st.subheader("Cara Kerja K-Means")
        st.write("K-Means menempatkan setiap observasi ke centroid terdekat, memperbarui centroid dari rata-rata anggota cluster, lalu mengulang proses sampai stabil. Nomor cluster tidak memiliki arti urutan; WorkInsight memberi label berdasarkan ranking rata-rata centroid pada empat indikator.")
    with a2:
        with st.container(border=True):
            st.markdown("#### Identitas Proyek")
            st.write("**Nama:** Sabrina Nur Umaya")
            st.write("**Program Studi:** Teknik Informatika")
            st.write("**Metode:** K-Means Clustering")
            st.write("**Judul:** Employee Productivity Analysis Using K-Means Clustering")
            st.write("**Reproducibility:** random_state=42, n_init=10")
        with st.container(border=True):
            st.markdown("#### Teknologi")
            st.write("Python • Streamlit • Pandas • NumPy • scikit-learn • Matplotlib • Seaborn • Plotly • Joblib")

    st.subheader("Tahapan Machine Learning")
    stages = [
        ("1", "Pengumpulan Data", "CSV bawaan sintetis atau file valid dari pengguna."),
        ("2", "EDA", "Memahami distribusi, outlier, korelasi, dan departemen."),
        ("3", "Preprocessing", "Imputasi, deduplikasi, winsorization, dan StandardScaler."),
        ("4", "Modeling", "K-Means pada empat indikator utama; PCA hanya untuk visualisasi."),
        ("5", "Evaluation", "Silhouette, Davies-Bouldin, Calinski-Harabasz, dan inertia."),
        ("6", "Interpretasi", "Ranking centroid, eksplorasi anggota, dan simulasi profil baru."),
    ]
    stage_columns = st.columns(3)
    for index, (number, title, description) in enumerate(stages):
        stage_columns[index % 3].markdown(f'<div class="step"><div class="step-number">{number}</div><h4>{title}</h4><p>{description}</p></div>', unsafe_allow_html=True)

    strengths, limitations = st.columns(2, gap="large")
    with strengths:
        st.subheader("Kelebihan")
        st.markdown("- Pipeline modular dan dapat diuji.\n- Dataset serta model dapat direproduksi.\n- Label cluster tidak bergantung pada nomor K-Means.\n- Upload, filter, evaluasi, dan ekspor tersedia dalam satu aplikasi.")
    with limitations:
        st.subheader("Keterbatasan")
        st.markdown("- Dataset bawaan bersifat sintetis.\n- K-Means sensitif terhadap bentuk cluster dan skala fitur.\n- Hasil berubah mengikuti data serta nilai k aktif.\n- Konteks pekerjaan kualitatif belum tercakup.")

    st.subheader("Sumber Dataset & Kesimpulan")
    st.write("Dataset bawaan dibuat oleh script `scripts/generate_dataset.py` sebanyak 300 profil fiktif dengan seed 42 dan hanya digunakan untuk demonstrasi akademik. WorkInsight berhasil memperlihatkan alur clustering end-to-end, tetapi hasilnya tetap merupakan segmentasi relatif yang perlu dibaca bersama konteks dan pertimbangan manusia.")
    st.warning("Data dan kategori tidak boleh dijadikan dasar tunggal untuk promosi, sanksi, kompensasi, pemecatan, atau keputusan ketenagakerjaan lainnya.")

st.markdown(
    '<div class="footer">WorkInsight • Proyek akademik Sabrina Nur Umaya • '
    'Analisis eksploratif, bukan sistem keputusan SDM otomatis</div>',
    unsafe_allow_html=True,
)
