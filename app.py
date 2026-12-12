import html
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_pipeline.joblib"
DATA_PATH = BASE_DIR / "dataset_berlabel.csv"
METRICS_PATH = BASE_DIR / "evaluation_metrics.json"
CM_IMAGE_PATH = BASE_DIR / "confusion_matrix_knn.png"

FEATURES = ["child_mort", "income", "gdpp"]
PRIORITY_ORDER = [
    "Prioritas Bantuan Tinggi",
    "Prioritas Bantuan Sedang",
    "Prioritas Bantuan Rendah",
]
CLASS_META = {
    "Prioritas Bantuan Tinggi": {
        "color": "#FCD34D",
        "tag": "TINGGI",
        "desc": "Indikator kematian balita tinggi dan pendapatan/PDB rendah.",
    },
    "Prioritas Bantuan Sedang": {
        "color": "#7DD3FC",
        "tag": "SEDANG",
        "desc": "Indikator sosial-ekonomi berada pada kategori menengah.",
    },
    "Prioritas Bantuan Rendah": {
        "color": "#5EEAD4",
        "tag": "RENDAH",
        "desc": "Pendapatan dan PDB per kapita tinggi dengan kematian balita rendah.",
    },
}

st.set_page_config(
    page_title="Klasifikasi Prioritas Bantuan Negara | KNN",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    """Apply dark slate palette, accessible focus rings, and responsive layout rules."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0E1218;
            color: #F1F5F9;
        }
        .block-container {
            max-width: 1200px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .app-header {
            border-bottom: 1px solid #60728B;
            padding-bottom: 1rem;
            margin-bottom: 1.5rem;
        }
        .app-header h1 {
            color: #F1F5F9;
            font-size: clamp(1.5rem, 2.4vw, 2.1rem);
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .app-header p {
            color: #A6B5CB;
            font-size: 0.95rem;
            margin: 0;
        }
        .surface-card {
            background-color: #161C26;
            border: 1px solid #5B6B82;
            border-radius: 8px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .result-card {
            background-color: #161C26;
            border: 1px solid #5B6B82;
            border-radius: 8px;
            padding: 1.25rem;
            margin-bottom: 1.15rem;
        }
        .status-chip {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            padding: 0.22rem 0.6rem;
            border-radius: 4px;
            border: 1px solid currentColor;
            margin-bottom: 0.55rem;
        }
        .result-title {
            color: #F1F5F9;
            font-size: 1.45rem;
            font-weight: 700;
            margin: 0 0 0.3rem 0;
        }
        .result-desc {
            color: #A6B5CB;
            font-size: 0.92rem;
            margin: 0;
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.25rem;
        }
        @media (max-width: 900px) {
            .metrics-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 520px) {
            .metrics-grid {
                grid-template-columns: 1fr;
            }
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1.25rem;
            }
        }
        .metric-card {
            background-color: #161C26;
            border: 1px solid #5B6B82;
            border-radius: 8px;
            padding: 1rem 1.1rem;
            min-width: 0;
        }
        .metric-label {
            color: #A6B5CB;
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .metric-value {
            color: #F1F5F9;
            font-size: 1.65rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .metric-sub {
            color: #A6B5CB;
            font-size: 0.8rem;
            margin-top: 0.25rem;
            font-variant-numeric: tabular-nums;
        }
        /* Ensure touch targets, pointer cursor, and focus outlines meet accessibility rules */
        button[data-baseweb="tab"] {
            min-height: 44px !important;
            padding: 0.55rem 1rem !important;
            cursor: pointer !important;
            color: #A6B5CB !important;
            font-weight: 600 !important;
        }
        div[data-baseweb="tab-list"] {
            flex-wrap: wrap !important;
            gap: 0.25rem !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #2DD4BF !important;
        }
        [data-testid="stFormSubmitButton"] button,
        .stButton button {
            min-height: 44px !important;
            cursor: pointer !important;
            border-radius: 6px !important;
            font-weight: 700 !important;
            background-color: #2DD4BF !important;
            color: #071B18 !important;
            border: 1px solid #2DD4BF !important;
        }
        [data-testid="stFormSubmitButton"] button:hover,
        .stButton button:hover {
            background-color: #5EEAD4 !important;
            border-color: #5EEAD4 !important;
            color: #071B18 !important;
        }
        [data-testid="stFormSubmitButton"] button:active,
        .stButton button:active {
            background-color: #14B8A6 !important;
            border-color: #14B8A6 !important;
            color: #071B18 !important;
        }
        [data-testid="stFormSubmitButton"] button:disabled,
        .stButton button:disabled {
            cursor: not-allowed !important;
            opacity: 0.55 !important;
        }
        [data-testid="stFormSubmitButton"] button:focus-visible,
        .stButton button:focus-visible,
        button[data-baseweb="tab"]:focus-visible,
        input:focus-visible {
            outline: 2px solid #2DD4BF !important;
            outline-offset: 2px !important;
        }
        [data-testid="stForm"] {
            background-color: #161C26;
            border: 1px solid #5B6B82;
            border-radius: 8px;
            padding: 1.15rem;
        }
        label, .stNumberInput label {
            color: #F1F5F9 !important;
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition: none !important;
                animation: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def predict_with_neighbors(
    pipeline,
    labeled_df: pd.DataFrame,
    child_mort: float,
    income: float,
    gdpp: float,
    top_k: int = 5,
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Predict priority class, class probabilities, and top-k closest countries."""
    input_df = pd.DataFrame(
        [{"child_mort": float(child_mort), "income": float(income), "gdpp": float(gdpp)}]
    )
    predicted_class = str(pipeline.predict(input_df)[0])

    raw_probs = pipeline.predict_proba(input_df)[0]
    class_to_prob = dict(zip(pipeline.classes_, raw_probs))
    prob_rows = [
        {
            "Kelas Prioritas": label,
            "Probabilitas": float(class_to_prob.get(label, 0.0)),
            "Persentase": f"{float(class_to_prob.get(label, 0.0)) * 100:.2f}%",
        }
        for label in PRIORITY_ORDER
    ]
    prob_df = pd.DataFrame(prob_rows)

    # Transform using the trained imputer + scaler so Euclidean distance matches KNN feature space
    preprocessor = pipeline[:-1]
    scaled_dataset = preprocessor.transform(labeled_df[FEATURES])
    scaled_input = preprocessor.transform(input_df)
    distances = np.linalg.norm(scaled_dataset - scaled_input, axis=1)

    neighbors_df = labeled_df[["country", *FEATURES, "Prioritas_Bantuan"]].copy()
    neighbors_df["Jarak Euclidean"] = np.round(distances, 4)
    neighbors_df = (
        neighbors_df.sort_values("Jarak Euclidean", ascending=True)
        .head(top_k)
        .rename(columns={"country": "Negara"})
        .reset_index(drop=True)
    )
    return predicted_class, prob_df, neighbors_df


def build_distribution_chart(labeled_df: pd.DataFrame):
    """Build a high-contrast dark-themed bar chart for target class counts."""
    counts = labeled_df["Prioritas_Bantuan"].value_counts()
    values = [int(counts.get(label, 0)) for label in PRIORITY_ORDER]
    colors = [CLASS_META[label]["color"] for label in PRIORITY_ORDER]

    fig, ax = plt.subplots(figsize=(7.6, 3.8), facecolor="#161C26")
    ax.set_facecolor("#161C26")

    bars = ax.bar(PRIORITY_ORDER, values, color=colors, width=0.52, edgecolor="#0E1218", linewidth=1)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            str(val),
            ha="center",
            va="bottom",
            color="#F1F5F9",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title(
        "Distribusi Jumlah Negara per Kelas Prioritas",
        color="#F1F5F9",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Jumlah Negara", color="#A6B5CB", fontsize=10)
    ax.set_ylim(0, max(values, default=1) * 1.18)
    ax.tick_params(axis="x", colors="#F1F5F9", labelsize=9.5)
    ax.tick_params(axis="y", colors="#A6B5CB", labelsize=9)
    ax.grid(axis="y", color="#2B3648", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)

    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color("#5B6B82")

    fig.tight_layout()
    return fig


def render_prediction_tab(pipeline, labeled_df: pd.DataFrame | None) -> None:
    col_form, col_result = st.columns([1, 1.45], gap="large")

    with col_form:
        st.subheader("Input Indikator Negara")
        with st.form("prediction_form"):
            child_mort = st.number_input(
                "Kematian Balita (child_mort, per 1.000 kelahiran)",
                min_value=0.0,
                max_value=500.0,
                value=19.3,
                step=0.5,
                format="%.2f",
                help="Rentang dataset: 2.60 hingga 208.00",
            )
            income = st.number_input(
                "Pendapatan Bersih per Kapita (income, USD)",
                min_value=0.0,
                max_value=500000.0,
                value=9960.0,
                step=100.0,
                format="%.0f",
                help="Rentang dataset: 609 hingga 125.000 USD",
            )
            gdpp = st.number_input(
                "PDB per Kapita (gdpp, USD)",
                min_value=0.0,
                max_value=500000.0,
                value=4660.0,
                step=100.0,
                format="%.0f",
                help="Rentang dataset: 231 hingga 105.000 USD",
            )
            submitted = st.form_submit_button("Prediksi Sekarang", type="primary")

        st.caption(
            "Nilai awal memakai median dataset Country-data.csv. "
            "Model memproses input melalui SimpleImputer dan StandardScaler sebelum KNN (k=5, Euclidean)."
        )

    with col_result:
        st.subheader("Hasil Klasifikasi & Negara Terdekat")
        if labeled_df is None:
            st.error("File dataset_berlabel.csv tidak ditemukan. Jalankan seluruh sel di train_model.ipynb.")
            return

        if not submitted:
            st.markdown(
                """
                <div class="surface-card">
                    <div class="result-title" style="font-size: 1.05rem;">Belum ada prediksi yang dijalankan</div>
                    <p class="result-desc">
                        Isi indikator child_mort, income, dan gdpp pada formulir di samping,
                        lalu tekan <strong>Prediksi Sekarang</strong> untuk melihat kelas prioritas,
                        probabilitas tiap kelas, dan 5 negara terdekat.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        with st.spinner("Menghitung prediksi KNN dan jarak Euclidean..."):
            try:
                predicted_class, prob_df, neighbors_df = predict_with_neighbors(
                    pipeline=pipeline,
                    labeled_df=labeled_df,
                    child_mort=child_mort,
                    income=income,
                    gdpp=gdpp,
                )
            except Exception as exc:
                st.error(f"Gagal memproses prediksi: {exc}")
                return

        meta = CLASS_META.get(
            predicted_class,
            {"color": "#2DD4BF", "tag": "HASIL", "desc": "Kelas prioritas hasil prediksi model KNN."},
        )
        safe_class = html.escape(predicted_class)
        safe_tag = html.escape(meta["tag"])
        safe_desc = html.escape(meta["desc"])
        accent_color = meta["color"]

        st.markdown(
            f"""
            <div class="result-card">
                <span class="status-chip" style="color: {accent_color};">PRIORITAS {safe_tag}</span>
                <div class="result-title">{safe_class}</div>
                <p class="result-desc">{safe_desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Probabilitas Setiap Kelas (`predict_proba`)**")
        st.dataframe(
            prob_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Probabilitas": st.column_config.NumberColumn(format="%.4f"),
            },
        )

        st.markdown("**5 Negara Terdekat dari `dataset_berlabel.csv`**")
        st.dataframe(
            neighbors_df,
            width="stretch",
            hide_index=True,
            column_config={
                "child_mort": st.column_config.NumberColumn(format="%.2f"),
                "income": st.column_config.NumberColumn(format="%,.0f"),
                "gdpp": st.column_config.NumberColumn(format="%,.0f"),
                "Jarak Euclidean": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        st.caption("Jarak Euclidean dihitung pada ruang fitur terskalakan (StandardScaler dari pipeline KNN).")


def render_evaluation_tab() -> None:
    st.subheader("Metrik Evaluasi Uji & Confusion Matrix")
    if not METRICS_PATH.exists():
        st.warning("File evaluation_metrics.json tidak ditemukan. Jalankan train_model.ipynb terlebih dahulu.")
    else:
        try:
            metrics = load_metrics()
        except Exception as exc:
            st.error(f"Gagal membaca evaluation_metrics.json: {exc}")
            metrics = None

        if metrics is not None:
            cards = [
                ("Accuracy", float(metrics.get("accuracy", 0.0))),
                ("Precision (Weighted)", float(metrics.get("precision", 0.0))),
                ("Recall (Weighted)", float(metrics.get("recall", 0.0))),
                ("F1-Score (Weighted)", float(metrics.get("f1_score", 0.0))),
            ]
            cards_html = "".join(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{html.escape(label)}</div>
                    <div class="metric-value">{val * 100:.2f}%</div>
                    <div class="metric-sub">Skor: {val:.4f}</div>
                </div>
                """
                for label, val in cards
            )
            st.markdown(f'<div class="metrics-grid">{cards_html}</div>', unsafe_allow_html=True)

    col_cm, col_rep = st.columns([1.15, 1], gap="large")
    with col_cm:
        st.markdown("**Confusion Matrix - KNN (k=5)**")
        if CM_IMAGE_PATH.exists():
            st.image(
                str(CM_IMAGE_PATH),
                width="stretch",
                caption="Evaluasi pada 25% data uji terstratifikasi (42 negara).",
                alt="Confusion Matrix model KNN k=5 untuk klasifikasi prioritas bantuan negara.",
            )
        else:
            st.warning("Gambar confusion_matrix_knn.png belum tersedia. Jalankan train_model.ipynb terlebih dahulu.")

    with col_rep:
        st.markdown("**Classification Report**")
        if METRICS_PATH.exists():
            try:
                report_text = load_metrics().get("classification_report", "")
                if report_text:
                    st.code(report_text, language="text")
                else:
                    st.info("Teks classification_report kosong di evaluation_metrics.json.")
            except Exception as exc:
                st.error(f"Gagal menampilkan classification_report: {exc}")


def render_exploration_tab(labeled_df: pd.DataFrame | None) -> None:
    st.subheader("Eksplorasi Dataset Berlabel")
    if labeled_df is None:
        st.warning("File dataset_berlabel.csv tidak ditemukan. Jalankan train_model.ipynb terlebih dahulu.")
        return

    st.caption(
        f"Total baris: {len(labeled_df)} negara | Total kolom: {labeled_df.shape[1]} | "
        "Target dibentuk dari K-Means (k=3) dan diurutkan berdasarkan rata-rata gdpp."
    )

    fig = build_distribution_chart(labeled_df)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.markdown("**Tabel Lengkap `dataset_berlabel.csv`**")
    st.dataframe(labeled_df, width="stretch", hide_index=True)


def main() -> None:
    inject_styles()

    st.markdown(
        """
        <div class="app-header">
            <h1>Klasifikasi Prioritas Bantuan Negara</h1>
            <p>Model tunggal K-Nearest Neighbors (k=5, Euclidean) pada indikator child_mort, income, dan gdpp.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.warning(
            "Model terlatih `knn_pipeline.joblib` belum ditemukan. "
            "Jalankan seluruh sel di `train_model.ipynb` terlebih dahulu untuk melatih model dan menghasilkan artefak."
        )
        st.stop()

    try:
        pipeline = load_pipeline()
    except Exception as exc:
        st.error(f"Gagal memuat `knn_pipeline.joblib`: {exc}")
        st.stop()

    labeled_df = None
    if DATA_PATH.exists():
        try:
            labeled_df = load_dataset()
        except Exception as exc:
            st.error(f"Gagal membaca `dataset_berlabel.csv`: {exc}")

    tab_pred, tab_eval, tab_explore = st.tabs(
        [
            "Prediksi Data Baru",
            "Hasil Training & Confusion Matrix",
            "Eksplorasi Dataset",
        ]
    )

    with tab_pred:
        render_prediction_tab(pipeline, labeled_df)
    with tab_eval:
        render_evaluation_tab()
    with tab_explore:
        render_exploration_tab(labeled_df)


if __name__ == "__main__":
    main()
