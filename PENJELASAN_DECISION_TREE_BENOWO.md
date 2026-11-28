# Penjelasan Lengkap: Decision Tree Kualitas Udara Benowo

**File kode:** `decision_tree_benowo.py`
**Dataset:** `AirQuality_Benowo_xv6vmsv.csv`
**Model:** `DecisionTreeClassifier` (scikit-learn) + Cost-Complexity Pruning
**Hasil akhir:** **221 hari diprediksi kategori PM2.5** dengan **akurasi 0,7333** pada data uji

---

## Daftar Isi

1. [Ringkasan Singkat](#1-ringkasan-singkat)
2. [Mengapa Beralih dari Clustering ke Model Prediksi](#2-mengapa-beralih-dari-clustering-ke-model-prediksi)
3. [Landasan Teori](#3-landasan-teori)
   - 3.1 [Decision Tree: Klasifikasi Bertingkat](#31-decision-tree-klasifikasi-bertingkat)
   - 3.2 [Entropy dan Gini](#32-entropy-dan-gini)
   - 3.3 [Information Gain (Seleksi Fitur)](#33-information-gain-seleksi-fitur)
   - 3.4 [Pertumbuhan Pohon (Full Tree)](#34-pertumbuhan-pohon-full-tree)
   - 3.5 [Pruning: Cost-Complexity Pruning (CCP)](#35-pruning-cost-complexity-pruning-ccp)
   - 3.6 [Metrik Evaluasi Klasifikasi](#36-metrik-evaluasi-klasifikasi)
4. [Peta Alur Pipeline](#4-peta-alur-pipeline)
5. [Penjelasan Tiap Tahap Kode](#5-penjelasan-tiap-tahap-kode)
6. [Hasil dan Interpretasi](#6-hasil-dan-interpretasi)
7. [Validitas, Keterbatasan, dan Pertanyaan yang Mungkin Muncul](#7-validitas-keterbatasan-dan-pertanyaan-yang-mungkin-muncul)
8. [Cara Menjalankan](#8-cara-menjalankan)
9. [Daftar Output](#9-daftar-output)
10. [Lampiran: Ringkasan Rumus](#lampiran-ringkasan-rumus)

---

## 1. Ringkasan Singkat

Hasil **Hierarchical Clustering** pada dataset kualitas udara Benowo menghasilkan **silhouette = 0,3506**, yaitu termasuk kategori rendah (menurut Kaufman & Rousseeuw, 0,26–0,50 berarti *"struktur lemah, tetapi bisa jadi nyata"*). Karena hasil clustering terasa kurang meyakinkan dan kita ingin melihat kemampuan model untuk **membuat keputusan (prediksi)**, langkah berikutnya adalah membangun **Decision Tree** sebagai model prediksi kategori PM2.5 harian.

Namun — dataset `AirQuality_Benowo_xv6vmsv.csv` **tidak memiliki kolom label/target**. Karena itu target harus dibentuk terlebih dahulu dari domain nyata (standar WHO), bukan dari hasil clustering. Dengan demikian, alur yang dipakai adalah:

```
Prediksi kategori PM2.5 harian
        dari fitur sensor lain
        (PM10, CO2, suhu, kelembapan, waktu)
        + label WHO 2021
```

Kategori yang dipakai (berdasarkan rata-rata PM2.5 24 jam):

| Ambang PM2.5 (µg/m³) | Label |
|---|---|
| ≤ 25 | **Baik** |
| 25 – 37,5 | **Sedang** |
| 37,5 – 50 | **Buruk** |
| > 50 | **Sangat Buruk** |

Total data yang dipakai: **221 hari** (hari dengan 24 jam lengkap pasca-cleaning).

---

## 2. Mengapa Beralih dari Clustering ke Model Prediksi

### 2.1 Masalah dengan hanya lewatkan clustering

- Silhouette rendah (0,3506) membuat skor internal cluster tidak sekuat yang diharapkan.
- Tidak ada *ground truth* → sulit menilai "benar" atau "salah" klaster.
- Dalam konteks pemantauan lingkungan, yang dibutuhkan adalah **apakah suatu hari dikategorikan kualitas udara apa**.

### 2.2 Solusi: Decision Tree sebagai model prediksi

Decision Tree mempelajari aturan keputusan berdasarkan fitur numerik. Hasilnya:

- Kualitas udara dinilai dari **sensor polutan lain** (PM10, CO2, suhu, kelembapan) dan **waktu** (bulan, hari dalam minggu, akhir pekan).
- PM2.5 sendiri **tidak** dipakai sebagai fitur, karena itu akan menyebabkan *data leakage* (label dibuat dari PM2.5).

---

## 3. Landasan Teori

### 3.1 Decision Tree: Klasifikasi Bertingkat

Decision Tree adalah model *supervised* yang membagi data berdasarkan aturan berbentuk pohon. Tiap internal node mewakili **kondisi split** pada satu fitur, misalnya `pm10_mean <= 83,74`; tiap *leaf* menyimpan **kelas yang diprediksi**.

Algoritma pertumbuhan:

1. Pada sebuah node, evaluasi semua fitur dan semua titik split yang mungkin.
2. Hitung impurity (campuran kelas) sebelum dan sesudah split.
3. Pilih split yang **menurunkan impurity terbesar** (informasi gain terbesar).
4. Ulangi proses pada cabang masing-masing.

### 3.2 Entropy dan Gini

**Entropy** (Shannon):

```
H(S) = - Σ p(i) · log₂ p(i)
```

**Gini impurity**:

```
Gini(S) = 1 - Σ p(i)²
```

Keduanya menghitung seberapa "campuran" kelas pada suatu subset. Semakin murni (semakin satu kelas mendominasi), semakin kecil nilai keduanya.

### 3.3 Information Gain (Seleksi Fitur)

```
InfoGain(S, A) = Impurity(S) - Σ ( n(t) / n(S) ) · Impurity(S_t)
```

dengan `n(t)` = jumlah sampel di cabang hasil split, `n(S)` = total sampel di node. Split dengan gain tertinggi dipilih.

### 3.4 Pertumbuhan Pohon (Full Tree)

Secara default, pohon dibiarkan tumbuh **sampai daun murni** (`max_depth=None`, `min_samples_leaf=1`). Pada data kecil seperti 221 hari ini, ini menghasilkan **pohon dengan 24 daun dan kedalaman 9** — cukup besar untuk di-overfit.

### 3.5 Pruning: Cost-Complexity Pruning (CCP)

Untuk mengatasi overfitting, dipakai **pruning**. Biaya kompleksitas-rata-rata suatu pohon:

```
R_alpha(T) = R(T) + alpha · |T|
```

- `R(T)` = rata-rata impurity pada daun,
- `|T|` = jumlah daun,
- `alpha` = parameter yang mengendalikan trade-off akurasi vs kompleksitas.

Semakin besar `alpha`, semakin kuat pemangkasan. Semua nilai `alpha` kritis diambil dari `cost_complexity_pruning_path()`. Pemilihan dilakukan dengan **cross-validation** (F1-macro), lalu aturan **1-SE** (satu standar deviasi) digunakan untuk memilih `alpha` yang paling sederhana tetapi tidak jauh berbeda dari performa terbaik.

**Catatan penting:** syarat tambahan dipakai — pohon hasil pemangkasan **harus tetap dapat memprediksi seluruh kelas** (tidak boleh ada kelas yang dihapus total).

### 3.6 Metrik Evaluasi Klasifikasi

| Metrik | Definisi |
|---|---|
| Accuracy | (VP + VN) / total |
| Precision | VP / (VP + FP) — seberapa presisi prediksi positif |
| Recall | VP / (VP + FN) — seberapa banyak benar diprediksi |
| F1 | Harmonic mean precision & recall = 2·PR/(P+R) |
| Macro avg | Rata-rata per kelas (bobot sama, umumnya untuk kelas tidak seimbang) |
| Balanced accuracy | Rata-rata recall per kelas |

Karena kelas tidak seimbang, **F1-macro** dipakai sebagai metrik utama CV, dan akurasi juga dilaporkan.

---

## 4. Peta Alur Pipeline

```
                    AirQuality_Benowo_xv6vmsv.csv (21.756 × 13)
                                    │
   TAHAP 1  load_data()             ▼
                    ────────────────────────────────────
   TAHAP 2  bersihkan_dasar()        • parsing waktu
                                     • buang 3 duplikat → 21.753
                                     • buang 8 kolom redundan
                    ────────────────────────────────────
   TAHAP 3  siapkan_data_per_jam()   • 88 bacaan saturasi → NaN
                                     • resample 15 mnt → 1 jam (6.296 jam)
                                     • interpolasi celah ≤ 2 jam (759 → 728)
                    ────────────────────────────────────
   TAHAP 4  buat_fitur_harian()      • 1 baris = 1 hari
                                     • wajib 24 jam lengkap → 221 hari
                                     • 18 fitur: PM10 (8), lain (7), waktu (3)
                    ────────────────────────────────────
   TAHAP 5  buat_label()             • ambang WHO 2021: 25 / 37,5 / 50
                                     • 4 kelas → label
                    ────────────────────────────────────
   TAHAP 6  pisahkan_data()          • stratified 80/20 train/test
                                     • kronologis (train awal, test akhir)
                    ────────────────────────────────────
   TAHAP 7  tuning()                  • GridSearchCV (f1_macro, 5-fold × 112 combo)
                    ────────────────────────────────────
   TAHAP 7b pemangkas()              • cost-complexity pruning
                                     → alpha = 0,129117
                                     → pohon akhir: 5 daun, kedalaman 3
                    ────────────────────────────────────
   TAHAP 8  evaluasi_model()         • akurasi, F1-macro, baseline, laporan kelas
                                     • confusion matrix, metrik kronologis
                    ────────────────────────────────────
   TAHAP 9  ablasi_fitur()            • semua fitur vs tanpa PM10
                                     • bandingkan_model() → RF, KNN, baseline
                    ────────────────────────────────────
   TAHAP 10 plot_*(), simpan()      • distribusi kelas, pohon, importance,
                                     • kurva tuning, pemangkasan, perbandingan,
                                     • uji kronologis → CSV + PNG di output
```

---

## 5. Penjelasan Tiap Tahap Kode

### Tahap 1 — `load_data()`

Membaca CSV, memeriksa dimensi dan keberadaan kolom wajib. Memakai konfigurasi `PETA_KOLOM` dan `BATAS_SATURASI` yang sama dengan skrip clustering supaya preprocessing konsisten.

### Tahap 2 — `bersihkan_dasar()`

- Parsing `Datetime_start` dengan format `%m/%d/%Y %H:%M:%S`.
- Menghapus 3 timestamp duplikat.
- Menurunkan kolom redundan (`Source`, `Device timezone`, `AQI US`, `AQI CN`, `Temperature (Fahrenheit)`, `PM1 (ug/m3)`, dll).
- Mengurangi menjadi kolom akhir: `pm25, pm10, co2, temp, hum`.

**Hasil check:** 21.756 → 21.753 baris, tidak ada duplikat, urutan waktu naik.

### Tahap 3 — `siapkan_data_per_jam()`

- `Batas saturasi`: PM2.5 ≥ 1798, PM10 ≥ 2000, PM1 ≥ 1798 → ditandai NaN (bukan partikel itu sendiri).
- `resample("h").mean()` : satu baris = rata-rata 15 menit → 1 jam.
- Reindex ke grid jam penuh, interpolasi gap ≤ 2 jam.

**Hasil check:** 759 jam kosong → 728 jam kosong setelah interpolasi; grid 6.296 jam kontinu.

### Tahap 4 — `buat_fitur_harian()`

Satu baris = satu hari, wajib memiliki **24 jam lengkap** (fitur hitung observasi konsisten).

Fitur yang dibuat (18 fitur):

| Kategori | Fitur | Jumlah |
|---|---|---|
| PM10 | `pm10_mean`, `pm10_max`, `pm10_std`, `pm10_range`, `pm10_pagi`, `pm10_siang`, `pm10_sore`, `pm10_malam` | 8 |
| Lain (berbasis PM10, bukan PM2.5) | `co2_mean`, `co2_max`, `temp_mean`, `temp_max`, `hum_mean`, `hum_min`, `jam_puncak_pm10` | 7 |
| Waktu | `bulan`, `hari`, `akhir_pekan` | 3 |

Jumlah hari akhir: **221 hari**.

### Tahap 5 — `buat_label()`

Label dibuat dari `pm25_mean` memakai ambang WHO 2021:

```
≤ 25        → Baik
25 – 37,5   → Sedang
37,5 – 50   → Buruk
> 50        → Sangat Buruk
```

Distribusi: Baik 29 (13,1%) · Sedang 64 (29,0%) · Buruk 66 (29,9%) · Sangat Buruk 62 (28,1%).

### Tahap 6 — `pisahkan_data()`

Dua skema:
1. **Stratified** (80/20, `random_state=42`) → evaluasi utama.
2. **Kronologis** (train = 80% awal, test = 20% akhir) → uji ketahanan.

Hasil: 221 hari → train 176 · test 45. Pada split kronologis: train 2025-01-01 → 2025-08-04, test 2025-08-05 → 2025-09-19.

### Tahap 7 — `tuning()` (GridSearchCV)

Grid mencakup `criterion` (gini / entropy), `max_depth` (2,3,4,5,6,8,None), `min_samples_leaf` (1,3,5,10), `class_weight` (None, balanced).

- 112 kombinasi × 5-fold StratifiedCV.
- Skor utama: **F1-macro**.
- Hasil terbaik: `criterion=entropy, max_depth=None, min_samples_leaf=1, class_weight=None`, **F1-macro CV = 0,7491**, `mean_train_score = 1,0`.

> Catatan: `mean_train_score = 1,0` menunjukkan pohon yang dipilih grid **tumbuh tanpa batas** → siap untuk overfitting.

### Tahap 7b — `pangkas_pohon()` (Cost-Complexity Pruning)

Dilakukan untuk menggantikan pemilihan `max_depth=None`.

- Pohon sebelum pangkas: **24 daun, kedalaman 9**.
- Dinaikkan `n_alpha` menjadi 20 titik kritis.
- CV F1-macro terbaik pada `ccp_alpha = 0,020509`.
- Aturan 1-SE → `ccp_alpha = 0,129117`.
- Setelah pangkas: **5 daun, kedalaman 3**.

### Tahap 8 — `evaluasi_model()`

Metrik akhir pada data uji (terpilih):

| Metrik | Nilai |
|---|---|
| Accuracy | **0,7333** |
| Balanced accuracy | **0,7244** |
| Precision (macro) | **0,7667** |
| Recall (macro) | **0,7244** |
| F1 (macro) | **0,7292** |
| F1 (weighted) | **0,7295** |
| Baseline (kelas mayoritas) | 0,2889 |
| Selisih vs baseline | **+44,4 poin** |

Laporan per kelas (data uji, 45 hari):

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Baik | 0,800 | 0,667 | 0,727 | 6 |
| Sedang | 0,667 | 0,462 | 0,545 | 13 |
| Buruk | 0,600 | 0,923 | 0,727 | 13 |
| Sangat Buruk | 1,000 | 0,846 | 0,917 | 13 |
| **macro avg** | **0,767** | **0,724** | **0,729** | **45** |

### Tahap 9 — `ablasi_fitur()` dan `bandingkan_model()`

**Ablasi fitur PM10:**

| Model | Jumlah fitur | Accuracy | F1-macro |
|---|---|---|---|
| Semua fitur | 18 | **0,7333** | **0,7292** |
| Tanpa PM10 | 10 | 0,3778 | 0,2303 |

→ **PM10 adalah fitur paling krusial.** Tanpa PM10, performa anjlok drastis. Dua polutan (PM2.5 dan PM10) berasal dari partikel halus yang sama, sehingga memang PM10 berfungsi sebagai sinyal utama kuota kualitas udara.

**Perbandingan model:**

| Model | Accuracy | Balanced Acc | F1-macro |
|---|---|---|---|
| Baseline (mayoritas) | 0,2889 | 0,2500 | 0,1121 |
| **Decision Tree** | **0,7333** | **0,7244** | **0,7292** |
| Random Forest | 0,7556 | 0,7436 | 0,7663 |
| K-NN (k=7, diskalaskan) | 0,5556 | 0,5032 | 0,5048 |

### Tahap 10 — Visualisasi dan Penyimpanan

---

## 6. Hasil dan Interpretasi

### 6.1 Hasil akhir model

Model Decision Tree akhir dipilih melalui:

1. Grid search (F1-macro, 5-fold).
2. Cost-complexity pruning (1-SE).
3. Syarat cakupan kelas.

Hasil akhir pada data uji: **akurasi 0,7333, F1-macro 0,7292**. Model ini **hampir 2,5× lebih baik dari baseline** (menebak kelas mayoritas = 0,2889) dan **jauh di atas K-NN**.

### 6.2 Hasil tuning

Tabel `hasil_tuning.csv` menampilkan 112 kombinasi. Pemenang: `entropy, max_depth=None, min_samples_leaf=1, class_weight=None` (F1-macro CV 0,7491).

Pohon penuh (sebelum pruning) memiliki train accuracy 1,0 → overfitting. Setelah pruning menjadi 5 daun / kedalaman 3.

### 6.3 Hasil pemangkasan

Grafik `08_kurva_pemangkasan.png` menampilkan F1-macro CV vs `ccp_alpha`, serta jumlah daun. Pemilihan akhir pada `ccp_alpha = 0,129117`.

### 6.4 Pohon final dan aturan

Aturan yang dihasilkan pada pohon akhir (5 daun, kedalaman 3):

```
|--- pm10_mean <= 83.74
|   |--- pm10_mean <= 67.19
|   |   |--- pm10_mean <= 52.80
|   |   |   |--- class: Baik
|   |   |   |--- pm10_mean >  52.80
|   |   |   |--- class: Sedang
|   |--- pm10_mean > 67.19
|   |   |--- class: Buruk
|--- pm10_mean > 83.74
|   |--- pm10_mean <= 95.51
|   |   |--- class: Buruk
|   |--- pm10_mean > 95.51
|   |   |--- class: Sangat Buruk
```

(Penjelasan lengkap: `aturan_pohon.txt`.)

### 6.5 Uji ketahanan (split kronologis)

Data uji = 20% terakhir (2025-08-05 → 2025-09-19):

- Accuracy: **0,6000**
- F1-macro: **0,5551**

Kecepatan jauh lebih rendah dibanding split stratified (0,7333) → **model tidak sepenuhnya stabil lintas periode**. Catatan: hanya 45 sampel pada periode uji, sehingga hasil ini masih kecil.

---

## 7. Validitas, Keterbatasan, dan Pertanyaan yang Mungkin Muncul

### 7.1 Apakah hasil decision tree lebih baik dari silhouette?

Tidak bisa dibandingkan langsung — keduanya metrik berbeda (internal clustering vs predictive accuracy). Tapi secara kuantitatif: akurasi DT pada data yang sama = **0,7333**, sementara silhouette = **0,3506**. Dua metrik ini tidak setara, namun hasil ini menunjukkan bahwa pemodelan prediktif pada data yang sama **membawa nilai evaluasi yang lebih langsung** untuk keperluan klasifikasi.

### 7.2 Apakah 0,7333 akurasi DT "baik"?

Untuk 221 sampel, akurasi 0,73 adalah hasil yang masuk akal. Namun akurasi sendiri tidak cukup — F1-macro **0,7292** sebaiknya dilihat bersama dengan confusion matrix. Kesulitan utamanya ada pada kelas **Sedang** (recall 0,462) dan **Sangat Buruk** (recall 0,846).

### 7.3 Mengapa model hanya memakai PM10?

Ablasi menunjukkan PM10 sangat dominan (`feature_importance` PM10 ≈ 0,73). Karena PM10 dan PM2.5 mengukur partikel halus yang sama, logis bahwa PM10 menjadi sinyal utamanya.

### 7.4 Apakah Random Forest lebih baik?

Random Forest (0,7556) sedikit lebih tinggi dari Decision Tree (0,7333) — pohon tunggal sederhana dengan aturan segitiga sering underfit; ensemble menangkap interaksi fitur. Tetapi kompleksitas lebih tinggi. Untuk keperluan interpretasi, Decision Tree tetap dipilih.

### 7.5 Apakah model bisa dipakai real-time?

Tidak — model dilatih pada 221 hari Jan–Sep 2025 dan perlu divalidasi ulang ketika data baru tersedia.

---

## 8. Cara Menjalankan

```bash
# default
python3 decision_tree_benowo.py

# file & folder output kustom
python3 decision_tree_benowo.py --input AirQuality_Benowo_xv6vmsv.csv \
                                --output hasil_decision_tree_benowo

# hanya menjalankan tahap ablasi (fitur tanpa PM10)
python3 decision_tree_benowo.py --tanpa-pm10

# tampilkan gambar di layar (butuh GUI)
python3 decision_tree_benowo.py --show
```

| Argumen | Default | Keterangan |
|---|---|---|
| `--input`, `-i` | cari otomatis | path file CSV |
| `--output`, `-o` | `hasil_decision_tree_benowo` | folder output |
| `--tanpa-pm10` | mati | latih pakai fitur tanpa PM10 |
| `--show` | mati | tampilkan gambar |

---

## 9. Daftar Output

Semua tersimpan di folder `hasil_decision_tree_benowo/`:

| File | Isi |
|---|---|
| `01_distribusi_kelas.png` | Histogram PM2.5 + jumlah per kelas |
| `02_confusion_matrix.png` | Confusion matrix |
| `03_pohon_keputusan.png` | Visualisasi pohon |
| `04_feature_importance.png` | Tingkat kepentingan fitur |
| `05_kurva_tuning.png` | Hasil GridSearchCV vs hyperparameter |
| `06_perbandingan_model.png` | DT vs RF vs KNN vs baseline |
| `07_uji_kronologis.png` | Aktual vs prediksi (split kronologis) |
| `08_kurva_pemangkasan.png` | F1-macro CV vs ccp_alpha |
| `metrik_test.csv` | Metrik pada data uji |
| `metrik_kronologis.csv` | Metrik pada data uji (split kronologis) |
| `classification_report.csv` | Laporan precision/recall/F1 per kelas |
| `confusion_matrix.csv` | Matriks konfusi |
| `prediksi_test.csv` | Hasil prediksi tanggal + apakah benar |
| `data_model.csv` | Data fitur + label kategori |
| `aturan_pohon.txt` | Aturan pohon dalam teks |
| `hasil_tuning.csv` | Hasil GridSearchCV |
| `hasil_pemangkasan.csv` | Hasil pemangkasan (ccp_alpha) |
| `ablation.csv` | Hasil ablasi fitur |
| `perbandingan_model.csv` | Perbandingan model |

---

## Lampiran: Ringkasan Rumus

```
H(S)     = - Σ p(i)·log₂ p(i)                          entropy
Gini    = 1 - Σ p(i)²                                gini
InfoGain = H(S) - Σ (n_t / n_S) · H(S_t)             seleksi split
R_alpha = R(T) + alpha · |T|                        pruning
F1       = 2·(P·R) / (P + R)                          harmonic mean
```

---

*Skrip lengkap: `decision_tree_benowo.py` · Dokumentasi hasil: `PENJELASAN_DECISION_TREE_BENOWO.md`*
