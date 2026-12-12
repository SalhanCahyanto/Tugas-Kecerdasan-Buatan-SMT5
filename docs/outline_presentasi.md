# Outline Presentasi Mini Project (7 Slide)

## Slide 1: Judul & Identitas
- **Judul**: Klasifikasi Prioritas Bantuan Negara Menggunakan K-Nearest Neighbors (KNN)
- **Identitas**: `[Nama / NIM / Kelas]` - Mata Kuliah Kecerdasan Buatan
- **Poin bicara**: Masalah subjektivitas penentuan prioritas bantuan dan tujuan membangun model KNN terukur (`>= 90%`) plus demo Streamlit.

## Slide 2: Rumusan Masalah, Data, & Batasan
- **Data**: `Country-data.csv` (167 negara, 10 kolom); dipilih 3 indikator (`child_mort`, `income`, `gdpp`).
- **Pembentukan label awal**: `KMeans(n_clusters=3)` pada fitur terstandardisasi, diurutkan berdasar rata-rata `gdpp` terendah ke tertinggi (`45` Tinggi, `91` Sedang, `31` Rendah).
- **Batasan**: Label berasal dari klastering awal (bukan label eksternal), dan hanya 3 dari 9 fitur numerik yang digunakan.

## Slide 3: Cara Kerja Algoritma KNN (`k=5`, Euclidean)
- **Pipeline**: `SimpleImputer(median)` -> `StandardScaler` -> `KNeighborsClassifier(k=5, euclidean)`.
- **Pseudocode ringkas**: Standardisasi z-score terhadap `X_train` (125 negara) -> hitung jarak Euclidean -> ambil 5 tetangga terdekat -> voting mayoritas.
- **Contoh penelusuran (`Namibia`)**: Vektor z-score `[0.3869, -0.4363, -0.4047]`, 5 tetangga terdekat (`South Africa`, `Congo, Rep.`, `Yemen`, `India`, `Bolivia`), hasil voting 3:2.

## Slide 4: Validasi Parameter & Pembanding (Data Latih)
- **5-Fold Stratified CV pada `X_train` saja** (menjaga `X_test` tetap terisolasi):
  - `KNN (k=5, Scaled)`: CV Acc `0.9520`
  - `KNN Tanpa Scaling (k=5)`: CV Acc `0.8400` (turun karena skala `income`/`gdpp` mendominasi)
  - `DummyClassifier (most_frequent)`: CV Acc `0.5440`
- **Alasan**: Membuktikan pentingnya `StandardScaler` sebelum perhitungan jarak Euclidean.

## Slide 5: Hasil Pengujian 3 Skenario & Confusion Matrix
- Tampilkan gambar `confusion_matrix_knn.png` dan 4 metrik uji (`Accuracy 97.62%`, `Precision 97.82%`, `Recall 97.62%`, `F1-Score 97.64%`).
- Ringkas tabel **3 Skenario**:
  1. **Normal**: 41/42 benar (`97.62%`).
  2. **Lebih sulit**: 6 sampel perbatasan (`max_proba < 1.0`), 5/6 benar (`83.33%`).
  3. **Batas / kegagalan**: Input `NaN` terimputasi median, `(0,0,0)` terprediksi `Sedang`, serta error `Namibia`.

## Slide 6: Demonstrasi Aplikasi Web (`app.py`)
- Jalankan `.\.venv\Scripts\streamlit.exe run app.py` secara langsung saat presentasi.
- **Alur demo**:
  1. Tab 1 (`Prediksi Data Baru`): Uji masukan normal (mis. profil mirip `Afghanistan`: `90.2, 1610, 553`), profil perbatasan (`Namibia`: `56.0, 8460, 5190`), dan kondisi batas (`0, 0, 0`).
  2. Tab 2 (`Hasil Training & Confusion Matrix`): Tunjukkan 4 kartu metrik dan `classification_report`.
  3. Tab 3 (`Eksplorasi Dataset`): Tunjukkan distribusi kelas dan tabel 167 negara.

## Slide 7: Kesimpulan, Keterbatasan, & Integritas Akademik
- **Kesimpulan**: Model KNN mencapai akurasi uji `97.62%`, selaras antara perhitungan manual step-by-step dan `scikit-learn` (`42/42` identik).
- **Saran perbaikan**: Gunakan label eksternal non-KMeans dan tambahkan validasi batas input untuk mencegah input kosong/ekstrem masuk ke prediksi.
- **Sumber & AI**: Dataset `Country-data.csv`, pustaka `scikit-learn` & `streamlit`; pengembangan kode dibantu AI dan diverifikasi penuh dengan pengujian notebook serta `AppTest`.
