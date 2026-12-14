# Klasifikasi Email Spam dengan Streamlit

Aplikasi ini menyediakan dua sumber data:

1. **Gunakan dataset bawaan**: file `data/completeSpamAssassin.csv` langsung dipakai saat aplikasi dibuka. Pengguna tidak perlu mengunggah CSV.
2. **Unggah dataset sendiri**: pengguna dapat memilih file CSV lain melalui sidebar aplikasi.

**Demo:** https://klasifikasi-spam-email.streamlit.app/

## Hasil Evaluasi

Model TF-IDF + Naive Bayes setelah optimasi, diuji pada 1.209 email (830 non-spam, 379 spam):

| Accuracy | Precision | Recall | F1-Score |
|---:|---:|---:|---:|
| 95,86% | 89,07% | 98,94% | 93,75% |

Precision, recall, dan F1-score di atas adalah untuk kelas spam.

## Struktur proyek

```text
Klasifikasi-Spam-Email/
├── app.py
├── ml_pipeline.py
├── visualizations.py
├── requirements.txt
├── README.md
└── data/
    └── completeSpamAssassin.csv
```

## Fungsi file

- **app.py**: halaman utama Streamlit, pemilihan sumber dataset, upload CSV, tombol training, dan tampilan hasil.
- **ml_pipeline.py**: preprocessing, pembagian data, pipeline TF-IDF + Naive Bayes, hyperparameter tuning, dan evaluasi.
- **visualizations.py**: confusion matrix, grafik metrik, ROC curve, Precision-Recall curve, feature importance, analisis error, dan distribusi panjang teks.
- **data/completeSpamAssassin.csv**: dataset bawaan yang dapat dipakai langsung dari aplikasi.
- **requirements.txt**: library yang diperlukan untuk menjalankan aplikasi.

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat atau buka repository GitHub aplikasi.
2. Unggah **seluruh isi folder proyek**, termasuk folder `data` dan file `data/completeSpamAssassin.csv`.
3. Buka Streamlit Community Cloud dan pilih repository tersebut.
4. Atur **Main file path** menjadi `app.py`.
5. Klik **Deploy** atau **Reboot app** setelah file baru berhasil dipush.

> Penting: Jangan unggah hanya file `app.py`. Folder `data` harus ikut masuk ke repository agar opsi **Gunakan dataset bawaan** bekerja di web Streamlit.

## Format dataset upload

Dataset tambahan harus berformat CSV dan memiliki minimal dua kolom berikut:

| Body | Label |
|---|---:|
| Isi email pertama | 0 |
| Isi email kedua | 1 |

Keterangan label:

- `0` = Non-Spam / Ham
- `1` = Spam

## Catatan deployment

Mode tuning awal memakai **5 kombinasi** dan **3 fold** agar lebih ringan untuk Streamlit Community Cloud. Proses tuning tetap menggunakan pipeline dan parameter grid yang sama seperti kode awal, tetapi dijalankan satu per satu dengan `n_jobs=1` dan `pre_dispatch=1` agar penggunaan memori lebih aman.
