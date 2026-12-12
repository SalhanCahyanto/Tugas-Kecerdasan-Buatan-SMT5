# Laporan Ringkas Mini Project Kecerdasan Buatan

**Judul:** Klasifikasi Prioritas Bantuan Negara Menggunakan Algoritma K-Nearest Neighbors (KNN)  
**Nama / NIM / Kelas:** `[Isi Nama Lengkap / NIM / Kelas Anda]`  
**Mata Kuliah / Dosen:** Kecerdasan Buatan / Feddy Setio Pribadi, Subiyanto  

---

## 1. Permasalahan dan Tujuan

### Latar Belakang dan Rumusan Masalah
Penyaluran bantuan pembangunan dan kemanusiaan internasional membutuhkan pemetaan kondisi sosial-ekonomi negara secara objektif agar bantuan tepat sasaran. Penilaian manual atas beberapa indikator sekaligus mudah menghasilkan keputusan yang tidak konsisten, terutama bagi negara yang berada di wilayah transisi antara kategori sangat membutuhkan dan menengah.

Rumusan masalah dalam proyek ini adalah: bagaimana mengklasifikasikan negara berdasarkan indikator kematian balita (`child_mort`), pendapatan bersih per kapita (`income`), dan PDB per kapita (`gdpp`) ke dalam tiga tingkat prioritas bantuan (`Prioritas Bantuan Tinggi`, `Prioritas Bantuan Sedang`, dan `Prioritas Bantuan Rendah`) menggunakan satu algoritma utama **K-Nearest Neighbors (KNN)**, lengkap dengan penelusuran jarak tetangga terdekatnya.

### Pihak Terbantu, Manfaat, dan Indikator Keberhasilan
- **Pihak terbantu**: Analis kebijakan, lembaga donor, dan mahasiswa/peneliti yang memerlukan simulasi cepat pemetaan prioritas bantuan negara.
- **Indikator keberhasilan terukur**:
  1. Model KNN (`k=5`, metrik Euclidean) mencapai `Accuracy` dan `F1-Score (weighted)` >= 90% pada data uji terpisah (`42` negara) serta melampaui baseline `DummyClassifier` dan `KNN tanpa scaling`.
  2. Program berjalan utuh dari pelatihan (`train_model.ipynb`) hingga simulasi interaktif (`app.py`) dan mampu menelusuri perhitungan jarak step-by-step secara identik dengan pustaka `scikit-learn`.

---

## 2. Data dan Rancangan

### Sumber Data dan Fitur
- **Sumber**: Dataset publik `Country-data.csv` (HELP International / Kaggle) berisi **167 baris negara** dan **10 kolom** (`country` beserta 9 indikator numerik sosial-ekonomi dan kesehatan). Data tidak memuat identitas individu ataupun klaim klinis.
- **Fitur terpilih**: `child_mort` (kematian anak di bawah 5 tahun per 1.000 kelahiran hidup; rentang `2.6` sampai `208.0`), `income` (pendapatan bersih per orang dalam USD; rentang `609` sampai `125.000`), dan `gdpp` (PDB per kapita dalam USD; rentang `231` sampai `105.000`). Kolom `country` dipisahkan agar tidak masuk sebagai fitur pelatihan.

### Pembentukan Target, Masukan, Keluaran, Asumsi, dan Batasan
- **Aturan pembentukan target**: Karena `Country-data.csv` belum memiliki kolom target kategorikal, `KMeans(n_clusters=3, random_state=42, n_init=10)` dijalankan pada ketiga fitur terstandardisasi sebagai pembuat label awal `Prioritas_Bantuan`. Ketiga klaster diurutkan berdasarkan rata-rata `gdpp` terendah ke tertinggi:
  - `Prioritas Bantuan Tinggi`: 45 negara (rata-rata `child_mort` `95.37`).
  - `Prioritas Bantuan Sedang`: 91 negara (rata-rata `child_mort` `21.15`).
  - `Prioritas Bantuan Rendah`: 31 negara (rata-rata `child_mort` `5.65`).
- **Masukan dan keluaran**: Masukan berupa nilai `child_mort`, `income`, dan `gdpp`. Keluaran berupa kelas `Prioritas_Bantuan`, probabilitas kelas (`predict_proba`), serta daftar 5 negara terdekat beserta jarak Euclidean.
- **Asumsi dan batasan**: Pelabelan awal `KMeans` dilakukan pada seluruh 167 baris sebelum pemisahan latih/uji, sehingga distribusi klaster ikut mendefinisikan batas kelas uji. Selain itu, 6 fitur lain (`exports`, `health`, `imports`, `inflation`, `life_expec`, `total_fer`) tidak dimasukkan ke model.

---

## 3. Algoritma

### Alasan Pemilihan KNN
KNN dipilih karena klasifikasi berbasis kemiripan jarak antarnegara sangat mudah dijelaskan kepada pengambil kebijakan: setiap prediksi dapat langsung dibuktikan dengan menampilkan 5 negara pembanding terdekat di dataset. Dengan ukuran data 167 negara dan 3 fitur numerik, kompleksitas komputasi KNN tetap ringan dan cepat saat demonstrasi.

### Tahapan Kerja dan Pseudocode
1. Pisahkan dataset berlabel menjadi data latih 75% (`125` negara) dan data uji 25% (`42` negara) dengan `train_test_split(..., stratify=y, random_state=42)`.
2. Bangun `Pipeline`: `SimpleImputer(strategy='median')` -> `StandardScaler()` -> `KNeighborsClassifier(n_neighbors=5, metric='euclidean')`.
3. Saat memprediksi sampel baru `x_query`, pipeline mengisi nilai kosong dengan median `X_train`, menghitung z-score `z = (x - mu_train) / sigma_train`, menghitung jarak Euclidean ke 125 negara latih, memilih `k=5` tetangga terdekat, lalu menentukan label lewat voting mayoritas.

```text
ALGORITMA KNN_PREDIKSI(X_train, y_train, x_query, k=5)
  Hitung median, mean (mu), dan std (sigma) per fitur dari X_train
  Z_train <- (ImputasiMedian(X_train, median) - mu) / sigma
  z_query <- (ImputasiMedian(x_query, median) - mu) / sigma
  Untuk setiap baris i di Z_train:
      dist[i] <- sqrt(sum((Z_train[i] - z_query)^2))
  tetangga <- 5 indeks dengan dist[i] terkecil
  kembalikan label mayoritas dari y_train[tetangga]
```

### Penelusuran Contoh Kecil (Kasus `Namibia`)
Pada uji manual di `train_model.ipynb`, fungsi `knn_predict_manual` menghasilkan **42/42 prediksi identik** dengan `knn_pipeline`. Penelusuran pada `Namibia` (`child_mort=56.0`, `income=8460`, `gdpp=5190`, label aktual `Prioritas Bantuan Sedang`):
- Setelah standardisasi terhadap `X_train` (`mu = [39.8016, 17288.184, 12562.736]`, `sigma = [41.8723, 20232.3333, 18216.6240]`), diperoleh vektor z-score `[0.3869, -0.4363, -0.4047]`.
- Lima tetangga terdekat di `X_train`:
  1. `South Africa` (`Prioritas Bantuan Sedang`, jarak `0.2163`)
  2. `Congo, Rep.` (`Prioritas Bantuan Tinggi`, jarak `0.2825`)
  3. `Yemen` (`Prioritas Bantuan Tinggi`, jarak `0.2900`)
  4. `India` (`Prioritas Bantuan Tinggi`, jarak `0.2983`)
  5. `Bolivia` (`Prioritas Bantuan Sedang`, jarak `0.3228`)
- Hasil voting `3` suara `Prioritas Bantuan Tinggi` berbanding `2` suara `Prioritas Bantuan Sedang`, sehingga KNN memprediksi `Prioritas Bantuan Tinggi` (`probabilitas 0.60`).

---

## 4. Implementasi dan Pengujian

### Bagian Kode Utama
- `train_model.ipynb`: Memuat data, pelabelan `KMeans`, split 75:25, pelatihan `Pipeline` KNN, ekspor `knn_pipeline.joblib` dan `evaluation_metrics.json`, implementasi manual `knn_predict_manual`, 5-Fold Stratified CV pada `X_train`, serta uji 3 skenario.
- `app.py`: Aplikasi Streamlit mandiri berisi Tab 1 (`Prediksi Data Baru`), Tab 2 (`Hasil Training & Confusion Matrix`), dan Tab 3 (`Eksplorasi Dataset`).

### Validasi Parameter pada Data Latih (5-Fold Stratified CV)
Agar data uji (`X_test`) tidak bocor ke pemilihan parameter, pembandingan dilakukan pada `X_train` (`125` sampel):
- `KNN (Scaled, Euclidean, k=1)`: CV Accuracy `0.9840 +/- 0.0196`, F1 `0.9840`
- `KNN (Scaled, Euclidean, k=3)`: CV Accuracy `0.9600 +/- 0.0438`, F1 `0.9558`
- `KNN (Scaled, Euclidean, k=5)`: CV Accuracy `0.9520 +/- 0.0392`, F1 `0.9474`
- `KNN (Scaled, Euclidean, k=7)`: CV Accuracy `0.9360 +/- 0.0408`, F1 `0.9315`
- `KNN (Scaled, Euclidean, k=9)`: CV Accuracy `0.9600 +/- 0.0438`, F1 `0.9560`
- `KNN (Scaled, Manhattan, k=5)`: CV Accuracy `0.9440 +/- 0.0408`, F1 `0.9393`
- `KNN Tanpa Scaling (Euclidean, k=5)`: CV Accuracy `0.8400 +/- 0.0253`, F1 `0.8343`
- `Baseline Dummy (Most Frequent)`: CV Accuracy `0.5440 +/- 0.0196`, F1 `0.3835`

### Tabel Hasil Pengujian 3 Skenario
| Skenario | Masukan / Parameter | Hasil Algoritma | Hasil Pembanding | Interpretasi |
|---|---|---|---|---|
| **Normal** | 42 data uji stratified; `k=5`, `StandardScaler`, `Euclidean` | Accuracy `0.9762` (97.62%), Precision `0.9782`, Recall `0.9762`, F1 `0.9764` (41/42 benar) | KNN Tanpa Scaling: Acc `0.9524`, F1 `0.9524`; Dummy Most Frequent: Acc `0.5476`, F1 `0.3875` | Model mencapai target >= 90% dan jauh mengungguli baseline mayoritas. |
| **Lebih sulit** | 6 sampel uji di zona transisi klaster (`max_proba < 1.0`: `Namibia`, `New Zealand`, `Cyprus`, `Eritrea`, `Bahamas`, `Turkmenistan`) | Accuracy `0.8333` (5/6 benar; gagal pada `Namibia` dengan voting 3:2) | Pada sampel tanpa scaling di CV latih, akurasi turun ke `0.8400` karena `income`/`gdpp` mendominasi `child_mort` | Di batas antarklaster, perbedaan jarak kecil dapat membalik mayoritas suara; `StandardScaler` krusial menjaga kontribusi `child_mort`. |
| **Batas / kegagalan** | Input hilang (`NaN`), ekstrem `(0, 0, 0)`, kontradiktif `(180, 5000, 90000)`, serta error `Namibia` | `gdpp=NaN` -> Tinggi (`1.00`); semua `NaN` -> Sedang (`1.00`); `(0,0,0)` -> Sedang (`1.00`); `Namibia` -> Tinggi (salah) | KNN Tanpa Scaling memprediksi `(180, 5000, 90000)` mengikuti besarnya angka `gdpp` | `SimpleImputer` mengisi seluruh input kosong menjadi median tanpa penolakan, dan input di luar distribusi latih memicu prediksi yang tidak bermakna secara kebijakan. |

---

## 5. Hasil dan Pembahasan

Pada 42 data uji (`confusion_matrix_knn.png`), rincian skor per kelas adalah:
- `Prioritas Bantuan Tinggi` (11 negara): Precision `0.92`, Recall `1.00`, F1-Score `0.96`.
- `Prioritas Bantuan Sedang` (23 negara): Precision `1.00`, Recall `0.96`, F1-Score `0.98`.
- `Prioritas Bantuan Rendah` (8 negara): Precision `1.00`, Recall `1.00`, F1-Score `1.00`.

### Analisis Kegagalan dan Keterbatasan
- **Kegagalan `Namibia`**: Nilai `child_mort=56.0` berada tepat di ambang batas bawah klaster `Prioritas Bantuan Tinggi` (`min=55.2`), sehingga voting 5 tetangga menghasilkan `3` suara `Tinggi` vs `2` suara `Sedang`.
- **Keterbatasan**:
  1. Label target `Prioritas_Bantuan` berasal dari `KMeans` pada seluruh 167 baris sebelum split, bukan label resmi dari lembaga donor.
  2. Penggunaan hanya 3 fitur mengabaikan indikator inflasi, harapan hidup, dan belanja kesehatan.
  3. Nilai `k=5` pada data kecil (`125` latih) rentan terbalik di perbatasan klaster.

---

## 6. Kesimpulan dan Referensi

### Kesimpulan dan Saran Perbaikan
Tujuan proyek tercapai: model KNN (`k=5`, `StandardScaler`, `Euclidean`) menghasilkan akurasi uji `97.62%` dan F1-Score `97.64%`, melampaui pembanding `DummyClassifier` (`54.76%`) dan `KNN tanpa scaling` (`95.24%`), serta dapat didemonstrasikan secara interaktif di `app.py`. Saran perbaikan ke depan: menggunakan label pakar/eksternal yang independen dari `KMeans`, menambahkan validasi rentang input sebelum imputasi median, dan menguji kontribusi fitur tambahan seperti `life_expec` dan `health`.

### Referensi dan Integritas Akademik
- **Sumber dataset**: `Country-data.csv` (HELP International Country Socio-Economic Dataset, 167 negara).
- **Pustaka Python**: `pandas`, `numpy`, `scikit-learn` (Pedregosa et al., 2011), `matplotlib`, `seaborn`, `joblib`, `streamlit`.
- **Catatan integritas dan penggunaan AI**: Struktur kode `train_model.ipynb`, antarmuka `app.py`, serta penyusunan draf analisis dan pengujian dibantu oleh asisten AI. Seluruh klaim numerik, kesesuaian implementasi manual vs `scikit-learn` (`42/42` identik), hasil 5-Fold CV, metrik uji, dan antarmuka Streamlit diverifikasi langsung dengan menjalankan kode dan skrip pengujian di lingkungan Python lokal.
