# -*- coding: utf-8 -*-
"""
Aplikasi Streamlit untuk klasifikasi email spam.

Jalankan secara lokal:
    streamlit run app.py
"""

# ==========================================
# 1. IMPORT LIBRARY
# ==========================================

import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ml_pipeline import (
    clean_dataset,
    format_best_params,
    train_and_evaluate,
)
from visualizations import (
    get_misclassified_emails,
    get_word_feature_importance,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_label_distribution,
    plot_model_performance,
    plot_precision_recall_curve,
    plot_prediction_errors,
    plot_reference_comparison,
    plot_roc_curve,
    plot_text_length_distribution,
)


# ==========================================
# KONFIGURASI HALAMAN STREAMLIT
# ==========================================

st.set_page_config(
    page_title="Klasifikasi Email Spam",
    page_icon="📧",
    layout="wide",
)

st.title("📧 Klasifikasi Email Spam")
st.caption(
    "TF-IDF Word + Character N-gram dengan optimasi Naive Bayes."
)


# ==========================================
# 2. UPLOAD DATASET
# ==========================================

@st.cache_data(show_spinner=False)
def read_csv_file(file_bytes: bytes) -> pd.DataFrame:
    """Membaca CSV dengan fallback encoding yang umum digunakan."""
    try:
        return pd.read_csv(io.BytesIO(file_bytes))
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")


def show_figure(fig) -> None:
    """Menampilkan lalu menutup figure agar memori tetap ringan."""
    st.pyplot(fig, width="content")
    plt.close(fig)


with st.sidebar:
    st.header("Pengaturan Model")

    test_size_percent = st.slider(
        "Data testing (%)",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        help="Kode awal menggunakan 20% data untuk testing.",
    )

    random_state = st.number_input(
        "Random state",
        min_value=0,
        value=42,
        step=1,
        help="Kode awal menggunakan random_state = 42.",
    )

    with st.expander("Pengaturan tuning"):
        n_iter = st.number_input(
            "Jumlah kombinasi RandomizedSearchCV",
            min_value=1,
            max_value=30,
            value=5,
            step=1,
            help=(
                "Mode aman untuk Streamlit Cloud memakai 5 kombinasi. "
                "Nilai awal kode penelitian, yaitu 30, tetap dapat dipilih."
            ),
        )

        cv = st.number_input(
            "Jumlah fold cross-validation",
            min_value=2,
            max_value=5,
            value=3,
            step=1,
            help=(
                "Mode aman untuk Streamlit Cloud memakai 3 fold. "
                "Nilai awal kode penelitian, yaitu 5, tetap dapat dipilih."
            ),
        )

    st.caption(
        "Mode aman cloud: 5 kombinasi × 3 fold, dijalankan satu per satu. "
        "Naikkan nilai secara bertahap setelah aplikasi stabil."
    )

    st.divider()
    st.info(
        "Dataset harus berupa CSV dan memiliki dua kolom: "
        "`Body` untuk isi email serta `Label` untuk kelas "
        "(0 = non-spam, 1 = spam)."
    )


uploaded_file = st.file_uploader(
    "Unggah dataset CSV",
    type=["csv"],
    help="Contoh nama file: completeSpamAssassin.csv",
)

if uploaded_file is None:
    st.info("Unggah dataset untuk memulai proses klasifikasi.")
    st.stop()

try:
    raw_df = read_csv_file(uploaded_file.getvalue())
    cleaned_df = clean_dataset(raw_df)
except Exception as exc:
    st.error(f"Dataset tidak dapat diproses: {exc}")
    st.stop()

current_signature = (
    uploaded_file.name,
    uploaded_file.size,
    test_size_percent,
    int(random_state),
    int(n_iter),
    int(cv),
)

# Hapus hasil lama saat file dataset atau pengaturan model berubah.
if st.session_state.get("dataset_signature") != current_signature:
    st.session_state.pop("spam_model_result", None)


# ==========================================
# 3. CEK DAN BERSIHKAN DATASET
# ==========================================

st.success(
    f"Dataset siap digunakan. Total data setelah pembersihan: "
    f"**{len(cleaned_df):,}** baris."
)

dataset_tab, modeling_tab, evaluation_tab, analysis_tab = st.tabs(
    [
        "Dataset",
        "Machine Learning",
        "Evaluasi",
        "Analisis Output",
    ]
)

with dataset_tab:
    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("Informasi Dataset")
        st.write(f"**Jumlah data:** {len(cleaned_df):,}")
        st.write(f"**Jumlah kolom:** {len(cleaned_df.columns)}")
        st.write("**Nama kolom:**", ", ".join(cleaned_df.columns.astype(str)))

        distribution_df = (
            cleaned_df["Label"]
            .value_counts()
            .reindex([0, 1], fill_value=0)
            .rename(index={0: "Non-Spam / Ham", 1: "Spam"})
            .rename("Jumlah")
            .reset_index()
            .rename(columns={"Label": "Kategori"})
        )
        st.dataframe(distribution_df, width="stretch", hide_index=True)

    with right_col:
        st.subheader("Distribusi Label")
        show_figure(plot_label_distribution(cleaned_df))

    st.subheader("Preview Dataset")
    st.dataframe(cleaned_df.head(10), width="stretch")


# ==========================================
# 5-8. PEMBAGIAN DATA, MODEL, TUNING, EVALUASI
# ==========================================

with modeling_tab:
    st.subheader("Proses Machine Learning")
    st.write(
        "Pipeline yang digunakan tetap sama: pembersihan teks, "
        "Word TF-IDF, Character TF-IDF, lalu Naive Bayes."
    )

    train_clicked = st.button(
        "Jalankan Training dan Optimasi Model",
        type="primary",
        width="stretch",
    )

    if train_clicked:
        try:
            with st.spinner(
                "Model sedang melakukan training dan hyperparameter tuning..."
            ):
                result = train_and_evaluate(
                    cleaned_df,
                    test_size=test_size_percent / 100,
                    random_state=int(random_state),
                    n_iter=int(n_iter),
                    cv=int(cv),
                )

            st.session_state["spam_model_result"] = result
            st.session_state["dataset_signature"] = current_signature
            st.success("Training dan evaluasi model selesai.")
        except Exception as exc:
            st.error(f"Training gagal dilakukan: {exc}")

    result = st.session_state.get("spam_model_result")

    if result is None:
        st.warning(
            "Klik tombol training untuk menjalankan pipeline dan menampilkan output."
        )
    else:
        metric_1, metric_2, metric_3 = st.columns(3)
        metric_1.metric("Data Training", f"{result['training_rows']:,}")
        metric_2.metric("Data Testing", f"{result['testing_rows']:,}")
        metric_3.metric("F1 Validasi Terbaik", f"{result['best_cv_f1']:.4f}")

        st.subheader("Parameter Terbaik")
        st.json(format_best_params(result["best_params"]))

        with st.expander("Struktur Pipeline"):
            st.code(str(result["best_model"]), language="text")


result = st.session_state.get("spam_model_result")

if result is None:
    with evaluation_tab:
        st.info("Hasil evaluasi muncul setelah proses training dijalankan.")
    with analysis_tab:
        st.info("Grafik, matriks, dan feature importance muncul setelah training.")
    st.stop()


# ==========================================
# 9-13. EVALUASI MODEL DAN KURVA
# ==========================================

with evaluation_tab:
    st.subheader("Hasil Evaluasi Model Optimasi")

    col_1, col_2, col_3, col_4 = st.columns(4)
    col_1.metric("Accuracy", f"{result['accuracy'] * 100:.2f}%")
    col_2.metric("Precision", f"{result['precision'] * 100:.2f}%")
    col_3.metric("Recall", f"{result['recall'] * 100:.2f}%")
    col_4.metric("F1-Score", f"{result['f1'] * 100:.2f}%")

    st.subheader("Classification Report")
    st.code(result["classification_report"], language="text")

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Confusion Matrix")
        show_figure(plot_confusion_matrix(result["confusion_matrix"]))

        cm_data = pd.DataFrame(
            {
                "Komponen": [
                    "True Negative",
                    "False Positive",
                    "False Negative",
                    "True Positive",
                ],
                "Jumlah": [
                    result["tn"],
                    result["fp"],
                    result["fn"],
                    result["tp"],
                ],
            }
        )
        st.dataframe(cm_data, width="stretch", hide_index=True)

    with right_col:
        st.subheader("Performa Model")
        show_figure(plot_model_performance(result))

    comparison_col, roc_col = st.columns(2)

    with comparison_col:
        st.subheader("Perbandingan dengan Artikel Acuan")
        show_figure(plot_reference_comparison(result))

    with roc_col:
        st.subheader("ROC Curve")
        roc_fig, roc_auc = plot_roc_curve(result["y_test"], result["y_score"])
        show_figure(roc_fig)
        st.metric("AUC Score", f"{roc_auc:.4f}")

    st.subheader("Precision-Recall Curve")
    pr_fig, ap_score = plot_precision_recall_curve(
        result["y_test"],
        result["y_score"],
    )
    show_figure(pr_fig)
    st.metric("Average Precision Score", f"{ap_score:.4f}")


# ==========================================
# 14-17. IMPORTANCE, KESALAHAN, DAN ANALISIS TEKS
# ==========================================

with analysis_tab:
    st.subheader("Feature Importance")

    spam_importance, nonspam_importance = get_word_feature_importance(
        result["best_model"],
        top_n=20,
    )

    importance_left, importance_right = st.columns(2)

    with importance_left:
        st.markdown("#### Top 20 Kata Indikator Spam")
        spam_fig = plot_feature_importance(
            spam_importance,
            word_column="Kata Indikator Spam",
            title="Top 20 Kata Indikator Email Spam",
            x_label="Skor Indikator Spam",
        )
        show_figure(spam_fig)
        st.dataframe(spam_importance, width="stretch", hide_index=True)

    with importance_right:
        st.markdown("#### Top 20 Kata Indikator Non-Spam")
        nonspam_fig = plot_feature_importance(
            nonspam_importance,
            word_column="Kata Indikator Non-Spam",
            title="Top 20 Kata Indikator Email Non-Spam",
            x_label="Skor Indikator Non-Spam",
        )
        show_figure(nonspam_fig)
        st.dataframe(nonspam_importance, width="stretch", hide_index=True)

    st.divider()
    error_col, text_col = st.columns(2)

    with error_col:
        st.subheader("Analisis Kesalahan Model")
        show_figure(plot_prediction_errors(result))
        st.write(
            f"**False Positive:** {result['fp']} email non-spam "
            "salah diprediksi sebagai spam."
        )
        st.write(
            f"**False Negative:** {result['fn']} email spam "
            "salah diprediksi sebagai non-spam."
        )

    with text_col:
        st.subheader("Distribusi Panjang Teks Email")
        length_fig, nonspam_mean, spam_mean = plot_text_length_distribution(
            result["cleaned_df"]
        )
        show_figure(length_fig)
        st.write(f"**Rata-rata panjang email non-spam:** {nonspam_mean:.2f} kata")
        st.write(f"**Rata-rata panjang email spam:** {spam_mean:.2f} kata")

    st.subheader("Contoh Prediksi yang Salah")
    misclassified_df = get_misclassified_emails(result, max_rows=20)

    if misclassified_df.empty:
        st.success("Tidak ada prediksi yang salah pada data testing.")
    else:
        st.dataframe(
            misclassified_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Probabilitas Spam": st.column_config.NumberColumn(
                    format="%.4f"
                )
            },
        )
