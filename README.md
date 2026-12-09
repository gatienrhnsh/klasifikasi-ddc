# Klasifikasi Buku ke Kelas DDC: Bidirectional LSTM vs IndoBERT

Proyek tugas akhir untuk mengklasifikasikan buku perpustakaan secara otomatis ke **10 kelas utama Dewey Decimal Classification (DDC)** berdasarkan metadata (judul, topik, catatan, dan penulis). Proyek ini membandingkan dua pendekatan NLP pada teks berbahasa Indonesia:

- **Bidirectional LSTM** yang dilatih dari nol
- **IndoBERT** (`indobenchmark/indobert-base-p2`) yang di-*fine-tune*

## Hasil

Model diuji pada sekitar 680 data uji (10% dari dataset).

| Model | Accuracy | F1 (weighted) | F1 (macro) |
|---|---|---|---|
| Bidirectional LSTM | 0.594 | 0.608 | 0.479 |
| **IndoBERT** | **0.747** | **0.744** | **0.710** |

![Perbandingan model](assets/model_comparison.png)

**Temuan utama:**
- IndoBERT unggul sekitar 15 poin akurasi. Selisih terbesar ada pada **F1 macro** (0.48 → 0.71), artinya IndoBERT jauh lebih baik di kelas-kelas kecil.
- Pada kelas yang datanya sedikit (400, 500, 600, 700), LSTM kesulitan: F1-nya 0.28–0.46, sedangkan IndoBERT 0.51–0.86. Representasi bahasa hasil pre-training membantu ketika data latih terbatas.
- LSTM mengalami **overfitting**: akurasi latih 0.94 di epoch ke-10, sementara akurasi validasi tertahan di sekitar 0.63.

![Riwayat training LSTM](assets/lstm_training_history.png)

## Dataset

- Sumber: data katalog buku dari sistem perpustakaan **SLiMS**, sebanyak 7.070 data. Setelah data tanpa nomor klasifikasi dibuang, tersisa 6.796 data.
- Fitur: gabungan `title`, `topics`, `notes`, dan `authors`
- Label: nomor klasifikasi DDC yang dipetakan ke kelas utama (000, 100, …, 900)
- Dataset **tidak disertakan** di repositori ini karena merupakan data milik perpustakaan.

Distribusi kelasnya sangat tidak seimbang. Di data latih, kelas 200 berisi sekitar 2.400 data, sedangkan kelas 700 hanya sekitar 30. Untuk menanganinya, kedua model memakai *class weight* `balanced`.

![Distribusi kelas](assets/class_distribution.png)

## Alur kerja

1. **EDA**: pengecekan kelengkapan metadata dan visualisasi t-SNE dari representasi TF-IDF
2. **Pra-pemrosesan**: penggabungan kolom metadata, case folding, pembersihan karakter non-huruf, dan pemetaan label ke kelas utama DDC
3. **Split data**: 80% latih, 10% validasi, 10% uji (stratified)
4. **Model 1**: Embedding → Bidirectional LSTM (128 unit) → Dropout → Dense, 10 epoch
5. **Model 2**: fine-tuning IndoBERT selama 5 epoch (learning rate 2e-5, max length 128) dengan *weighted cross-entropy loss*
6. **Evaluasi**: classification report, confusion matrix, dan analisis kesalahan per kelas

| Confusion matrix LSTM | Confusion matrix IndoBERT |
|---|---|
| ![](assets/lstm_confusion_matrix.png) | ![](assets/bert_confusion_matrix.png) |

## Catatan & keterbatasan

- **Set uji kedua model tidak identik.** Split kedua (validasi/uji) pada bagian IndoBERT tidak memakai `stratify`, sehingga komposisi kelasnya sedikit berbeda dari set uji LSTM. Perbandingan ini tetap memberi gambaran yang jelas, tapi belum *apple-to-apple* sepenuhnya.
- **Input teks kedua model sedikit berbeda.** LSTM memakai teks yang sudah dibersihkan dari karakter non-huruf, sedangkan IndoBERT memakai teks yang hanya diubah ke huruf kecil.
- Stopword removal dan stemming (Sastrawi) hanya didemonstrasikan pada beberapa sampel, tidak diterapkan pada data latih.
- LSTM dilatih tanpa *early stopping*. Hasil LSTM kemungkinan bisa lebih baik dengan early stopping di sekitar epoch 8–9.

## Struktur repositori

```
├── notebooks/
│   └── klasifikasi_ddc_lstm_vs_indobert.ipynb
├── assets/          # grafik hasil
├── data/            # taruh dataset di sini (tidak di-commit)
├── requirements.txt
└── README.md
```

## Cara menjalankan

Notebook ini dirancang untuk **Google Colab dengan GPU**, karena fine-tuning IndoBERT butuh waktu sekitar 10–15 menit di GPU.

1. Buka notebook di Colab, lalu pilih *Runtime → Change runtime type → GPU*.
2. Siapkan dataset dengan format yang sama (kolom `title`, `classification`, `notes`, `authors`, `topics`), lalu ubah `DATA_PATH` di bagian **2. Memuat data**.
3. Jalankan semua sel dari atas.

Untuk menjalankan secara lokal:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/klasifikasi_ddc_lstm_vs_indobert.ipynb
```

## Teknologi

Python · pandas · scikit-learn · TensorFlow/Keras · PyTorch · Hugging Face Transformers · Sastrawi · Matplotlib/Seaborn

## Penulis

**Gatien Naufal Raihansah**
