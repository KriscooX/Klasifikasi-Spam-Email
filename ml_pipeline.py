# -*- coding: utf-8 -*-
"""
Modul machine learning untuk klasifikasi email spam.

Bagian ini memuat seluruh proses inti model:
- pembersihan data
- preprocessing teks
- pembagian data
- pipeline TF-IDF + Naive Bayes
- hyperparameter tuning
- evaluasi model
"""

# ==========================================
# 1. IMPORT LIBRARY
# ==========================================

import re
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ==========================================
# 3. CEK DAN BERSIHKAN DATASET
# ==========================================

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Membersihkan dataset tanpa mengubah logika pembersihan dari kode awal.

    Dataset wajib memiliki kolom:
    - Body  : isi email
    - Label : 0 untuk non-spam dan 1 untuk spam
    """
    required_columns = {"Body", "Label"}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {missing_text}. "
            "Dataset harus memiliki kolom 'Body' dan 'Label'."
        )

    cleaned_df = df.copy()

    # Hapus kolom indeks jika ada
    for col in ["Unnamed: 0", "Unnamed: 0.1"]:
        if col in cleaned_df.columns:
            cleaned_df = cleaned_df.drop(columns=[col])

    # Hapus missing value pada Body dan Label
    cleaned_df = cleaned_df.dropna(subset=["Body", "Label"])

    # Pastikan label berbentuk integer
    try:
        cleaned_df["Label"] = cleaned_df["Label"].astype(int)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "Kolom Label harus berisi angka 0 untuk non-spam dan 1 untuk spam."
        ) from exc

    valid_labels = set(cleaned_df["Label"].unique())
    if not valid_labels.issubset({0, 1}):
        raise ValueError(
            "Kolom Label hanya boleh memuat 0 untuk non-spam dan 1 untuk spam."
        )

    if cleaned_df["Label"].nunique() < 2:
        raise ValueError(
            "Dataset harus memiliki kedua kelas, yaitu Label 0 dan Label 1."
        )

    return cleaned_df


# ==========================================
# 4. PREPROCESSING TEKS
# ==========================================
# Catatan:
# - Angka TIDAK dihapus karena angka seperti 500 bisa menjadi ciri spam.
# - URL tidak dihapus total, tetapi dinormalisasi agar sinyalnya tetap ada.
# - Email address dinormalisasi menjadi token khusus.

def clean_email_text(text: Any) -> str:
    """Membersihkan satu isi email sesuai proses pada kode asli."""
    text = str(text).lower()

    # Normalisasi URL dan email
    text = re.sub(r"\S+@\S+", " emailaddr ", text)
    text = re.sub(r"https?://", " http ", text)
    text = re.sub(r"www\.", " www ", text)

    # Hilangkan karakter HTML umum
    text = re.sub(r"&[a-z]+;", " ", text)

    # Pertahankan huruf dan angka
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Hapus spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_series(texts: pd.Series) -> pd.Series:
    """Menerapkan pembersihan teks pada seluruh data email."""
    return pd.Series(texts).fillna("").astype(str).apply(clean_email_text)


# ==========================================
# 5. MEMBAGI DATA TRAINING DAN TESTING
# ==========================================

def split_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Membagi Body dan Label menjadi data training serta testing."""
    X = df["Body"]
    y = df["Label"]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


# ==========================================
# 6. MODEL TF-IDF + NAIVE BAYES OPTIMASI
# ==========================================

def build_pipeline() -> Pipeline:
    """
    Membentuk pipeline yang sama dengan kode awal:
    preprocessing -> word TF-IDF + char TF-IDF -> Naive Bayes.
    """
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
    )

    features = FeatureUnion(
        [
            ("word_tfidf", word_tfidf),
            ("char_tfidf", char_tfidf),
        ]
    )

    pipeline = Pipeline(
        [
            ("cleaner", FunctionTransformer(preprocess_series, validate=False)),
            ("features", features),
            ("nb", MultinomialNB()),
        ]
    )

    return pipeline


# ==========================================
# 7. HYPERPARAMETER TUNING
# ==========================================

def get_param_grid() -> Dict[str, Any]:
    """Mengembalikan parameter tuning yang sama seperti kode awal."""
    return {
        "features__word_tfidf__ngram_range": [(1, 1), (1, 2)],
        "features__word_tfidf__max_features": [10000, 20000, 30000],
        "features__word_tfidf__min_df": [1, 2],
        "features__word_tfidf__sublinear_tf": [True, False],

        "features__char_tfidf__ngram_range": [(3, 5), (4, 6)],
        "features__char_tfidf__max_features": [10000, 20000],
        "features__char_tfidf__min_df": [2, 3],

        "nb": [MultinomialNB(), ComplementNB()],
        "nb__alpha": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0],
    }


def tune_model(
    X_train: pd.Series,
    y_train: pd.Series,
    n_iter: int = 30,
    cv: int = 5,
    random_state: int = 42,
) -> RandomizedSearchCV:
    """
    Menjalankan RandomizedSearchCV dengan penggunaan memori yang aman
    untuk Streamlit Community Cloud.

    Pipeline, parameter grid, scoring, dan metode optimasi tetap sama.
    Perbedaannya hanya pada eksekusi paralel: n_jobs=1 dan pre_dispatch=1
    mencegah banyak proses TF-IDF dibuat bersamaan di server cloud.
    """
    pipeline = build_pipeline()

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=get_param_grid(),
        n_iter=n_iter,
        scoring="f1",
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        pre_dispatch=1,
        return_train_score=False,
        error_score="raise",
        verbose=0,
    )

    search.fit(X_train, y_train)
    return search


# ==========================================
# 8. EVALUASI MODEL TERBAIK PADA DATA TESTING
# ==========================================

def evaluate_model(
    best_model: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Menghitung metrik evaluasi model terbaik pada data testing."""
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    nb_model = best_model.named_steps["nb"]
    spam_index = list(nb_model.classes_).index(1)
    y_score = best_model.predict_proba(X_test)[:, spam_index]

    return {
        "y_pred": y_pred,
        "y_score": y_score,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["Non-Spam", "Spam"],
            zero_division=0,
        ),
        "classification_report_dict": classification_report(
            y_test,
            y_pred,
            target_names=["Non-Spam", "Spam"],
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    n_iter: int = 30,
    cv: int = 5,
) -> Dict[str, Any]:
    """
    Menjalankan alur model end-to-end tanpa memindahkan output visual ke modul ini.
    """
    cleaned_df = clean_dataset(df)
    X_train, X_test, y_train, y_test = split_data(
        cleaned_df,
        test_size=test_size,
        random_state=random_state,
    )

    search = tune_model(
        X_train,
        y_train,
        n_iter=n_iter,
        cv=cv,
        random_state=random_state,
    )

    best_model = search.best_estimator_
    evaluation = evaluate_model(best_model, X_test, y_test)

    return {
        "cleaned_df": cleaned_df,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "X_test": X_test,
        "y_test": y_test,
        "best_model": best_model,
        "best_params": search.best_params_,
        "best_cv_f1": search.best_score_,
        **evaluation,
    }


def format_best_params(best_params: Dict[str, Any]) -> Dict[str, str]:
    """
    Mengubah nilai parameter menjadi teks agar aman ditampilkan pada Streamlit.
    """
    return {key: str(value) for key, value in best_params.items()}
