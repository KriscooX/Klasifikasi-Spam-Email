# Klasifikasi Email Spam dengan Streamlit

Struktur proyek:

```text
streamlit_spam_classifier/
├── app.py
├── ml_pipeline.py
├── visualizations.py
├── requirements.txt
└── README.md
```

## Fungsi setiap file

- **app.py**: halaman utama Streamlit, upload CSV, tombol training, dan tampilan hasil.
- **ml_pipeline.py**: preprocessing, pembagian data, pipeline TF-IDF + Naive Bayes, hyperparameter tuning, dan evaluasi.
- **visualizations.py**: confusion matrix, grafik metrik, ROC curve, Precision-Recall curve, feature importance, analisis error, dan distribusi panjang teks.
- **requirements.txt**: library yang diperlukan saat deployment.

Pemisahan hanya memindahkan fungsi ke modul berbeda. Logika inti dari kode awal tetap dipakai:
- `Body` sebagai input teks
- `Label` sebagai target
- cleaning teks yang sama
- Word TF-IDF + Character TF-IDF
- `MultinomialNB` dan `ComplementNB`
- `RandomizedSearchCV`, `n_iter=30`, `cv=5`, `scoring='f1'`
- metrik accuracy, precision, recall, F1-score, confusion matrix, ROC, PR curve, dan kata indikator

## Menjalankan secara lokal

1. Buka terminal pada folder proyek.
2. Install dependency:

```bash
pip install -r requirements.txt
```

3. Jalankan aplikasi:

```bash
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru.
2. Unggah semua file proyek ini ke repository tersebut.
3. Buka Streamlit Community Cloud.
4. Pilih repository GitHub tadi.
5. Atur **Main file path** menjadi:

```text
app.py
```

6. Klik **Deploy**.

## Format dataset

Unggah file CSV dengan minimal dua kolom berikut:

| Body | Label |
|---|---:|
| Isi email pertama | 0 |
| Isi email kedua | 1 |

Keterangan label:
- `0` = Non-Spam / Ham
- `1` = Spam

> Catatan: Training dengan `RandomizedSearchCV` dapat cukup berat pada dataset besar. Untuk deployment awal, pakai pengaturan bawaan atau kecilkan `n_iter` dari sidebar jika diperlukan.


## Perbaikan untuk Streamlit Community Cloud

Versi ini memakai `n_jobs=1` dan `pre_dispatch=1` pada `RandomizedSearchCV`.
Tujuannya agar training tidak membuat banyak proses TF-IDF secara bersamaan.
Hal tersebut sering membuat aplikasi cloud berhenti ketika tuning berjalan.

Pengaturan awal antarmuka menggunakan **5 kombinasi** dan **3 fold**. Pipeline dan parameter grid tidak diubah.
Nilai penelitian semula, yaitu `n_iter=30` dan `cv=5`, masih dapat dipilih setelah aplikasi terbukti stabil.
