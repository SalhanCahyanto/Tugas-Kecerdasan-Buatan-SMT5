# Klasifikasi Prioritas Bantuan Negara dengan K-Nearest Neighbors (KNN)

Proyek ini mengimplementasikan algoritma **K-Nearest Neighbors (KNN)** untuk mengklasifikasikan negara ke dalam 3 kategori prioritas bantuan (`Prioritas Bantuan Tinggi`, `Prioritas Bantuan Sedang`, `Prioritas Bantuan Rendah`) berdasarkan indikator `child_mort`, `income`, dan `gdpp`.

## Struktur Berkas

- `Country-data.csv`: Dataset asli berisi 167 negara dan 10 kolom (sumber: dataset publik *Country-data* / HELP International).
- `train_model.ipynb`: Notebook pelatihan model KNN, implementasi KNN step-by-step, validasi 5-fold CV pada data latih, pengujian 3 skenario, analisis kasus gagal (`Namibia`), dan ekspor artefak.
- `app.py`: Aplikasi web interaktif berbasis Streamlit dengan 3 tab (prediksi data baru, evaluasi & confusion matrix, eksplorasi dataset).
- `requirements.txt`: Daftar pustaka Python yang diperlukan.
- `.streamlit/config.toml`: Konfigurasi tema gelap antarmuka Streamlit.
- Artefak hasil eksekusi `train_model.ipynb`: `dataset_berlabel.csv`, `knn_pipeline.joblib`, `evaluation_metrics.json`, dan `confusion_matrix_knn.png`.
- `docs/`: Draf dokumen penugasan (`usulan_mini_project.md`, `laporan_mini_project.md`, `outline_presentasi.md`).

## Cara Menjalankan

1. Pastikan berada di direktori proyek dan aktifkan atau gunakan Python virtual environment `.venv`:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Jalankan seluruh sel di `train_model.ipynb` (pilih kernel `.venv`) untuk melatih model dan menghasilkan artefak.
3. Jalankan aplikasi web Streamlit:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
4. Buka `http://localhost:8501` di browser. Tekan `Ctrl+C` di terminal untuk menghentikan server.

## Ringkasan Metodologi & Batasan

- **Algoritma utama**: `KNeighborsClassifier(n_neighbors=5, metric='euclidean')` di dalam `Pipeline(SimpleImputer(strategy='median'), StandardScaler(), KNeighborsClassifier)`.
- **Pelabelan awal**: Karena `Country-data.csv` belum memiliki kolom target kategorikal, `KMeans(n_clusters=3, random_state=42, n_init=10)` dipakai untuk membentuk label awal `Prioritas_Bantuan` berdasarkan urutan rata-rata `gdpp` terendah ke tertinggi.
- **Batasan**: Model hanya memakai 3 dari 9 indikator numerik (`child_mort`, `income`, `gdpp`), dan pelabelan awal `KMeans` dilakukan pada seluruh 167 baris sebelum split latih/uji.
