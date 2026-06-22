# -*- coding: utf-8 -*-
"""
Modul output analisis dan visualisasi.

Bagian ini hanya menangani output:
- distribusi label
- matriks kebingungan
- metrik performa
- perbandingan artikel acuan
- ROC dan Precision-Recall Curve
- kata indikator spam/non-spam
- analisis kesalahan
- distribusi panjang teks
"""

# ==========================================
# IMPORT LIBRARY
# ==========================================

from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from ml_pipeline import clean_email_text


# ==========================================
# 3. VISUALISASI DISTRIBUSI LABEL
# ==========================================

def plot_label_distribution(df: pd.DataFrame) -> plt.Figure:
    """Membuat grafik distribusi label email."""
    label_count = df["Label"].value_counts().reindex([0, 1], fill_value=0)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Non-Spam / Ham", "Spam"], [label_count[0], label_count[1]])
    ax.set_title("Distribusi Label Email")
    ax.set_xlabel("Kategori")
    ax.set_ylabel("Jumlah Data")
    fig.tight_layout()

    return fig


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(cm: np.ndarray) -> plt.Figure:
    """Membuat confusion matrix model terbaik."""
    fig, ax = plt.subplots(figsize=(6, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-Spam", "Spam"],
    )
    disp.plot(ax=ax, colorbar=False)

    ax.set_title("Confusion Matrix Model TF-IDF + Naive Bayes Optimasi")
    fig.tight_layout()

    return fig


# ==========================================
# 10. VISUAL PERFORMA MODEL
# ==========================================

def plot_model_performance(results: Dict[str, Any]) -> plt.Figure:
    """Membuat grafik accuracy, precision, recall, dan F1-score."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    scores = [
        results["accuracy"],
        results["precision"],
        results["recall"],
        results["f1"],
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(metrics, scores)

    ax.set_ylim(0, 1.05)
    ax.set_title("Performa Model TF-IDF + Naive Bayes")
    ax.set_ylabel("Nilai Evaluasi")

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{score * 100:.2f}%",
            ha="center",
            fontsize=10,
        )

    fig.tight_layout()
    return fig


# ==========================================
# 11. PERBANDINGAN DENGAN ARTIKEL ACUAN
# ==========================================

def plot_reference_comparison(results: Dict[str, Any]) -> plt.Figure:
    """
    Membandingkan hasil model dengan nilai artikel acuan Loh & Kamarudin (2022).
    Angka acuan dipertahankan dari kode awal.
    """
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

    # Nilai artikel acuan berdasarkan Loh & Kamarudin (2022)
    acuan_accuracy = 0.9828
    acuan_precision = 0.9932
    acuan_recall = 0.9455
    acuan_f1 = 0.9688

    hasil_kamu = [
        results["accuracy"],
        results["precision"],
        results["recall"],
        results["f1"],
    ]
    hasil_acuan = [
        acuan_accuracy,
        acuan_precision,
        acuan_recall,
        acuan_f1,
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bar1 = ax.bar(x - width / 2, hasil_acuan, width, label="Artikel Acuan")
    bar2 = ax.bar(x + width / 2, hasil_kamu, width, label="Penelitian Ini")

    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Nilai Evaluasi")
    ax.set_title("Perbandingan Performa Model dengan Artikel Acuan")
    ax.legend()

    for bars in [bar1, bar2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.015,
                f"{height * 100:.2f}%",
                ha="center",
                fontsize=9,
            )

    fig.tight_layout()
    return fig


# ==========================================
# 12. ROC CURVE
# ==========================================

def plot_roc_curve(y_test: pd.Series, y_score: np.ndarray) -> Tuple[plt.Figure, float]:
    """Membuat ROC Curve dan menghitung AUC."""
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--")

    ax.set_title("ROC Curve Model TF-IDF + Naive Bayes")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")

    fig.tight_layout()
    return fig, roc_auc


# ==========================================
# 13. PRECISION-RECALL CURVE
# ==========================================

def plot_precision_recall_curve(
    y_test: pd.Series,
    y_score: np.ndarray,
) -> Tuple[plt.Figure, float]:
    """Membuat Precision-Recall Curve dan menghitung Average Precision."""
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_score)
    ap_score = average_precision_score(y_test, y_score)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        recall_curve,
        precision_curve,
        label=f"Average Precision = {ap_score:.4f}",
    )

    ax.set_title("Precision-Recall Curve Model TF-IDF + Naive Bayes")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")

    fig.tight_layout()
    return fig, ap_score


# ==========================================
# 14. TOP 20 KATA INDIKATOR SPAM
# 15. TOP 20 KATA INDIKATOR NON-SPAM
# ==========================================

def get_word_feature_importance(
    best_model: Any,
    top_n: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mengambil kata indikator berdasarkan selisih log probability kelas spam dan non-spam.

    Naive Bayes tidak menggunakan atribut feature_importances_ seperti model tree.
    Karena itu, importance dihitung dari perbedaan feature_log_prob_ antar-kelas,
    sama seperti konsep pada kode awal.
    """
    features_step = best_model.named_steps["features"]
    nb_model = best_model.named_steps["nb"]

    # Ambil nama fitur dari FeatureUnion
    try:
        feature_names = features_step.get_feature_names_out()
    except AttributeError:
        word_names = features_step.transformer_list[0][1].get_feature_names_out()
        char_names = features_step.transformer_list[1][1].get_feature_names_out()
        feature_names = np.concatenate(
            [
                np.array(["word_tfidf__" + name for name in word_names]),
                np.array(["char_tfidf__" + name for name in char_names]),
            ]
        )

    feature_names = np.array(feature_names)

    # Ambil index kelas
    ham_index = list(nb_model.classes_).index(0)
    spam_index = list(nb_model.classes_).index(1)

    log_prob = nb_model.feature_log_prob_

    # Filter hanya fitur word_tfidf agar interpretatif
    word_mask = np.array(
        [name.startswith("word_tfidf__") for name in feature_names]
    )

    word_feature_names = feature_names[word_mask]
    word_feature_names_clean = np.array(
        [name.replace("word_tfidf__", "") for name in word_feature_names]
    )

    spam_indicator = (log_prob[spam_index] - log_prob[ham_index])[word_mask]
    nonspam_indicator = (log_prob[ham_index] - log_prob[spam_index])[word_mask]

    top_spam_idx = np.argsort(spam_indicator)[-top_n:][::-1]
    top_nonspam_idx = np.argsort(nonspam_indicator)[-top_n:][::-1]

    spam_df = pd.DataFrame(
        {
            "Kata Indikator Spam": word_feature_names_clean[top_spam_idx],
            "Skor": spam_indicator[top_spam_idx],
        }
    )

    nonspam_df = pd.DataFrame(
        {
            "Kata Indikator Non-Spam": word_feature_names_clean[top_nonspam_idx],
            "Skor": nonspam_indicator[top_nonspam_idx],
        }
    )

    return spam_df, nonspam_df


def plot_feature_importance(
    importance_df: pd.DataFrame,
    word_column: str,
    score_column: str = "Skor",
    title: str = "Top 20 Kata Indikator",
    x_label: str = "Skor Indikator",
) -> plt.Figure:
    """Membuat grafik horizontal untuk top kata indikator."""
    plot_df = importance_df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(plot_df[word_column], plot_df[score_column])
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Kata/Fitur")

    fig.tight_layout()
    return fig


# ==========================================
# 16. ANALISIS KESALAHAN MODEL
# ==========================================

def plot_prediction_errors(results: Dict[str, Any]) -> plt.Figure:
    """Membuat grafik jumlah false positive dan false negative."""
    error_labels = ["False Positive", "False Negative"]
    error_values = [results["fp"], results["fn"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(error_labels, error_values)

    ax.set_title("Jumlah Kesalahan Prediksi Model")
    ax.set_ylabel("Jumlah Data")

    ymax = max(error_values) if max(error_values) > 0 else 1
    ax.set_ylim(0, ymax + max(1, ymax * 0.20))

    for bar, value in zip(bars, error_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(0.2, ymax * 0.03),
            str(value),
            ha="center",
            fontsize=11,
        )

    fig.tight_layout()
    return fig


def get_misclassified_emails(
    results: Dict[str, Any],
    max_rows: int = 20,
) -> pd.DataFrame:
    """Menampilkan sampel email yang salah diprediksi."""
    comparison = pd.DataFrame(
        {
            "Isi Email": results["X_test"].astype(str).values,
            "Label Aktual": results["y_test"].values,
            "Label Prediksi": results["y_pred"],
            "Probabilitas Spam": results["y_score"],
        }
    )

    errors = comparison[
        comparison["Label Aktual"] != comparison["Label Prediksi"]
    ].copy()

    errors["Jenis Kesalahan"] = np.where(
        (errors["Label Aktual"] == 0) & (errors["Label Prediksi"] == 1),
        "False Positive",
        "False Negative",
    )

    return errors.head(max_rows)


# ==========================================
# 17. DISTRIBUSI PANJANG TEKS EMAIL
# ==========================================

def get_text_length_summary(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Menghitung panjang teks email spam dan non-spam setelah cleaning."""
    analysis_df = df.copy()
    analysis_df["clean_body"] = analysis_df["Body"].apply(clean_email_text)
    analysis_df["text_length"] = analysis_df["clean_body"].apply(
        lambda text: len(text.split())
    )

    spam_length = analysis_df[analysis_df["Label"] == 1]["text_length"]
    nonspam_length = analysis_df[analysis_df["Label"] == 0]["text_length"]

    return spam_length, nonspam_length


def plot_text_length_distribution(df: pd.DataFrame) -> Tuple[plt.Figure, float, float]:
    """Membuat histogram distribusi panjang teks email."""
    spam_length, nonspam_length = get_text_length_summary(df)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(nonspam_length, bins=50, alpha=0.7, label="Non-Spam")
    ax.hist(spam_length, bins=50, alpha=0.7, label="Spam")

    ax.set_title("Distribusi Panjang Teks Email")
    ax.set_xlabel("Jumlah Kata")
    ax.set_ylabel("Frekuensi")
    ax.legend()

    fig.tight_layout()

    return fig, float(nonspam_length.mean()), float(spam_length.mean())
