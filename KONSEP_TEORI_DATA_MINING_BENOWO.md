# Konsep dan Teori Data Mining: Dataset Kualitas Udara Benowo

**Dataset:** `AirQuality_Benowo_xv6vmsv.csv` (sensor AirVisual Pro `xv6vmsv`, Benowo – Surabaya)
**Tujuan dokumen:** jadi "peta besar" project. Isinya menjelaskan **kenapa** tiap langkah dan algoritma dipilih, plus teori yang mendasarinya, supaya kamu bisa mempertanggungjawabkan project ini di depan dosen.
**Dokumen pendamping (detail teknis per algoritma):**
- `PENJELASAN_HIERARCHICAL_BENOWO.md`: clustering hierarki
- `PENJELASAN_DECISION_TREE_BENOWO.md`: klasifikasi decision tree

---

## Daftar Isi

1. [Gambaran Singkat Project](#1-gambaran-singkat-project)
2. [Kerangka Kerja Data Mining (KDD dan CRISP-DM)](#2-kerangka-kerja-data-mining-kdd-dan-crisp-dm)
3. [Memahami Data (Data Understanding)](#3-memahami-data-data-understanding)
4. [Persiapan Data (Data Preprocessing)](#4-persiapan-data-data-preprocessing)
5. [Jenis-Jenis Tugas Data Mining](#5-jenis-jenis-tugas-data-mining)
6. [Rekomendasi Algoritma untuk Dataset Ini](#6-rekomendasi-algoritma-untuk-dataset-ini)
7. [Teori Clustering (Unsupervised)](#7-teori-clustering-unsupervised)
8. [Teori Klasifikasi (Supervised)](#8-teori-klasifikasi-supervised)
9. [Teori Evaluasi Model](#9-teori-evaluasi-model)
10. [Teori Pendukung: Anomali dan Peramalan Deret Waktu](#10-teori-pendukung-anomali-dan-peramalan-deret-waktu)
11. [Jebakan Metodologis yang Harus Kamu Pahami](#11-jebakan-metodologis-yang-harus-kamu-pahami)
12. [Ringkasan Hasil Project Saat Ini](#12-ringkasan-hasil-project-saat-ini)
13. [Latihan Tanya-Jawab dengan Dosen](#13-latihan-tanya-jawab-dengan-dosen)
14. [Glosarium](#14-glosarium)

---

## 1. Gambaran Singkat Project

**Pertanyaan bisnis/riset:**
> *"Bagaimana pola kualitas udara (terutama PM2.5) di Benowo, dan bisakah kita mengelompokkan serta memprediksi kategori kualitas udara harian dari data sensor?"*

**Alur project dalam satu kalimat:**
Data sensor 15-menit dibersihkan, diringkas jadi data per jam lalu per hari, kemudian (1) **dikelompokkan** dengan clustering untuk mencari pola alami, dan (2) **diklasifikasikan** dengan decision tree untuk memprediksi kategori PM2.5 harian versi WHO.

```
CSV mentah (21.756 baris, 15 menit)
   │  cleaning: duplikat, kolom redundan, saturasi sensor
   ▼
Data per jam (6.296 jam) ── interpolasi celah ≤ 2 jam
   ▼
Data per hari (221 hari lengkap) ── feature engineering
   ├──► Clustering (Hierarchical Ward, K-Means)  → pola/profil hari
   └──► Klasifikasi (Decision Tree, + RF, KNN)   → prediksi kategori WHO
```

---

## 2. Kerangka Kerja Data Mining (KDD dan CRISP-DM)

### 2.1 Apa itu data mining?
**Data mining** adalah proses menemukan **pola yang valid, baru, berguna, dan dapat dipahami** dari data berukuran besar (definisi Fayyad dkk., 1996). Data mining adalah satu tahap inti dari proses yang lebih besar, yaitu **KDD (Knowledge Discovery in Databases)**.

### 2.2 Tahapan KDD
| Tahap KDD | Artinya | Di project ini |
|---|---|---|
| 1. Selection | Memilih data yang relevan | Memilih kolom PM2.5, PM10, CO2, suhu, kelembapan |
| 2. Preprocessing | Membersihkan data | Buang duplikat, tandai saturasi 1798/2000, isi celah |
| 3. Transformation | Mengubah bentuk data | Resampling ke jam/hari, log1p, z-score, fitur harian |
| 4. Data Mining | Menerapkan algoritma | Hierarchical clustering, K-Means, Decision Tree |
| 5. Interpretation/Evaluation | Menilai dan memaknai pola | Silhouette, akurasi, F1, aturan pohon, profil klaster |

### 2.3 CRISP-DM (versi industri)
CRISP-DM punya 6 fase siklik: **Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment**. Bedanya dengan KDD: CRISP-DM menekankan bahwa prosesnya **berulang**. Project ini contohnya: hasil clustering yang strukturnya lemah (silhouette 0,35) membuat kita kembali ke fase *Modeling* dan beralih ke klasifikasi.

> **Kalimat untuk dosen:** "Kami mengikuti alur KDD/CRISP-DM. Sebagian besar usaha ada di preprocessing, karena data sensor punya masalah saturasi, duplikat, dan celah waktu."

---

## 3. Memahami Data (Data Understanding)

### 3.1 Profil dataset (hasil pemeriksaan)
| Aspek | Nilai |
|---|---|
| Baris | 21.756 |
| Kolom | 13 |
| Periode | 1 Jan 2025 00:01 – 20 Sep 2025 07:43 |
| Interval | mayoritas 15 menit (20.896 selisih), sebagian 30/45 menit |
| Missing value (sel kosong) | 0, **tetapi** ada 759 jam tanpa data dan satu celah terpanjang ±15 hari |
| Timestamp duplikat | 3 |
| Bacaan saturasi | 88 baris PM2.5 = 1798 dan PM10 = 2000 |

### 3.2 Tipe data dan tipe atribut
Dalam teori data mining, atribut dibagi menurut **skala pengukuran**:

| Skala | Ciri | Contoh di dataset |
|---|---|---|
| Nominal | Kategori tanpa urutan | `Source`, `Device timezone` (konstan, jadi dibuang) |
| Ordinal | Kategori berurutan | Label WHO: Baik < Sedang < Buruk < Sangat Buruk (dibuat sendiri) |
| Interval | Selisih bermakna, nol tidak mutlak | Suhu (°C) |
| Rasio | Nol mutlak, perbandingan bermakna | PM2.5, PM10, CO2, kelembapan |

Dataset ini juga merupakan **data deret waktu (time series)**, artinya urutan baris penting dan observasi yang berdekatan saling berkorelasi (*autokorelasi*). Hasil pengukuran: autokorelasi PM2.5 per jam pada lag-1 = **0,72**, dan PM2.5 harian pada lag-1 = **0,60**. Konsekuensinya dibahas di [§11](#11-jebakan-metodologis-yang-harus-kamu-pahami).

### 3.3 Statistik deskriptif dan bentuk distribusi
| Variabel | Mean | Median | Maks | Catatan |
|---|---|---|---|---|
| PM2.5 (µg/m³) | 50,9 | 35 | 1798 | **Menceng kanan (right-skewed)** |
| PM10 (µg/m³) | 89,3 | 66 | 2000 | Menceng kanan |
| CO2 (ppm) | 430 | 424 | 642 | Relatif stabil |
| Suhu (°C) | 29,1 | 28,6 | 38,8 | Hampir simetris |
| Kelembapan (%) | 79,4 | 82 | 97 | Sedikit menceng kiri |

**Konsep penting:** kalau **mean jauh di atas median**, distribusinya menceng kanan, artinya ada sedikit nilai ekstrem yang sangat besar. Inilah alasan teoretis untuk (a) memakai **median/Spearman** yang lebih tahan outlier, dan (b) memakai **transformasi log** sebelum clustering.

### 3.4 Korelasi antar variabel (Spearman, setelah saturasi dibuang)
|      | PM2.5 | PM10 | PM1 | CO2 | Suhu | Lembap |
|---|---|---|---|---|---|---|
| PM2.5 | 1 | **0,96** | **1,00** | 0,50 | −0,22 | 0,19 |
| CO2 | 0,50 | 0,51 | 0,48 | 1 | −0,68 | 0,69 |
| Suhu | −0,22 | −0,23 | −0,17 | −0,68 | 1 | **−0,86** |

- **Pearson** mengukur hubungan *linear* dan sensitif terhadap outlier.
- **Spearman** mengukur hubungan *monoton* berbasis peringkat, jadi lebih cocok untuk data menceng seperti PM.
- Temuan penting: PM1 ≈ PM2.5 (ρ = 1,00) dan PM10 sangat dekat dengan PM2.5 (ρ = 0,96). Ini memicu isu **multikolinearitas** dan **kebocoran target** ([§11.1](#111-data-leakage-kebocoran-informasi)).

### 3.5 Pola temporal (hasil EDA)
- **Pola harian (diurnal):** median PM2.5 tertinggi pada **06.00–07.00 (±50–52 µg/m³)** dan terendah pada **12.00–14.00 (±22 µg/m³)**. Penjelasan fisikanya: pada pagi hari *lapisan batas atmosfer* masih rendah (inversi suhu) sehingga polutan "terperangkap", lalu siang hari udara panas naik dan polutan terdispersi. Ini sejalan dengan korelasi negatif suhu–PM.
- **Pola bulanan:** Januari–Maret (musim hujan) lebih bersih (median ±26–30), sedangkan April–Juli (peralihan/kemarau) lebih tinggi. **Juli** punya mean 151,8 tetapi median hanya 49, tanda ada **episode polusi ekstrem** (dugaan kuat terkait kebakaran/pembakaran di kawasan TPA Benowo) beserta bacaan saturasi.

---

## 4. Persiapan Data (Data Preprocessing)

> Prinsip *"garbage in, garbage out"*: kualitas model tidak akan lebih baik daripada kualitas datanya.

### 4.1 Data cleaning
| Masalah | Teori/alasan | Tindakan |
|---|---|---|
| Timestamp duplikat | Satu waktu harus = satu observasi | Dibuang |
| Kolom konstan | Varians nol = tidak ada informasi | `Source`, `Device timezone` dibuang |
| Kolom redundan | Fahrenheit = konversi linear Celsius; `Datetime_end` = `Datetime_start` | Dibuang |
| Kolom turunan target | AQI US/CN dihitung **dari** PM2.5 | Dibuang (mencegah leakage) |
| **Saturasi sensor** | Nilai 1798/2000 adalah batas alat, bukan nilai asli (*censored data*) | Diubah jadi `NaN` |
| Nilai fisika mustahil | PM10 < PM2.5 atau negatif | Dicek: 0 kasus (data konsisten) |

**Outlier vs error:** tidak semua nilai ekstrem itu salah. PM2.5 = 900 saat terjadi kebakaran adalah **outlier asli** (fenomena nyata, jadi dipertahankan). PM2.5 = 1798 yang berulang persis adalah **error pengukuran** (artefak alat, jadi dibuang). Membedakan keduanya butuh **pengetahuan domain**.

### 4.2 Penanganan missing value
Teori jenis missing data (Rubin):
- **MCAR** (*Missing Completely At Random*): hilang acak murni, misalnya Wi-Fi putus sebentar.
- **MAR** (*Missing At Random*): hilangnya bergantung pada variabel lain yang teramati.
- **MNAR** (*Missing Not At Random*): hilangnya bergantung pada nilainya sendiri. **Contohnya saturasi:** data "hilang" justru karena polusinya terlalu tinggi.

Strategi yang dipakai:
- **Interpolasi linear** hanya untuk celah **≤ 2 jam**, karena pada jarak sependek itu autokorelasi tinggi sehingga tebakan linear masuk akal.
- Celah panjang **tidak diisi** (mengisi 15 hari kosong sama saja mengarang data), dan hanya **hari dengan 24 jam lengkap** yang dipakai: 221 dari 263 hari.

### 4.3 Data transformation
1. **Resampling/agregasi** (15 menit → 1 jam → 1 hari): mengurangi noise dan menyamakan interval yang tidak seragam. Ini termasuk konsep **data reduction**.
2. **Feature engineering**: membuat atribut baru yang lebih informatif, misalnya `pm10_mean`, `pm10_max`, `pm10_std`, rata-rata pagi/siang/sore/malam, `jam_puncak`, `bulan`, `akhir_pekan`.
3. **Transformasi log (`log1p`)**: memampatkan nilai besar sehingga distribusi menceng kanan jadi lebih simetris. `log1p(x) = ln(1+x)` dipakai supaya aman untuk x = 0.
4. **Normalisasi/standardisasi**:
   - **Z-score**: `z = (x − μ) / σ`, sehingga setiap fitur punya mean 0 dan std 1.
   - **Min-Max**: `x' = (x − min) / (max − min)`, sehingga nilai berada di rentang 0–1.
   - **Kenapa perlu?** Algoritma berbasis **jarak** (K-Means, Hierarchical, KNN) akan didominasi fitur bernilai besar (CO2 ±430) dibanding fitur kecil (suhu ±29). **Decision tree tidak butuh scaling**, karena ia hanya membandingkan ambang pada satu fitur dalam satu waktu.
5. **Diskretisasi (binning berbasis domain)**: PM2.5 harian kontinu diubah jadi 4 kelas berdasarkan ambang **WHO 2021** (≤25, 25–37,5, 37,5–50, >50 µg/m³). Inilah cara kita **membuat label** untuk supervised learning, karena dataset aslinya tidak punya label.

### 4.4 Feature selection dan dimensionality reduction
- **Feature selection** = memilih sebagian fitur, misalnya membuang PM1 dan AQI karena redundan. Metodenya bisa *filter* (korelasi), *wrapper* (coba kombinasi), atau *embedded* (fitur yang dipilih otomatis oleh decision tree lewat *feature importance*).
- **PCA (Principal Component Analysis)** = memproyeksikan data ke sumbu baru (komponen utama) yang memaksimalkan varians. Di project ini PCA dipakai **hanya untuk visualisasi** klaster dalam 2D, bukan untuk membentuk klaster.

---

## 5. Jenis-Jenis Tugas Data Mining

| Tugas | Kategori | Pertanyaan yang dijawab | Relevan untuk dataset ini? |
|---|---|---|---|
| **Klasifikasi** | Prediktif, supervised | "Hari ini masuk kategori WHO apa?" | ✅ Ya (sudah dikerjakan) |
| **Regresi** | Prediktif, supervised | "Berapa nilai PM2.5 besok?" | ✅ Ya (peramalan) |
| **Clustering** | Deskriptif, unsupervised | "Ada berapa tipe hari polusi?" | ✅ Ya (sudah dikerjakan) |
| **Deteksi anomali** | Deskriptif | "Kapan terjadi kejadian tidak biasa?" | ✅ Sangat relevan (episode Juli) |
| **Asosiasi** | Deskriptif | "Kondisi X sering muncul bersama Y?" | ⚠️ Kurang cocok (data numerik kontinu) |
| **Peramalan deret waktu** | Prediktif | "Bagaimana tren ke depan?" | ✅ Relevan, tapi perlu baseline jujur |

**Supervised vs unsupervised:**
- *Supervised learning* belajar dari pasangan (X, y) yang punya label/jawaban. Contohnya Decision Tree yang belajar memetakan fitur ke kategori WHO.
- *Unsupervised learning* hanya punya X tanpa label, lalu mencari struktur sendiri. Contohnya clustering yang mengelompokkan hari mirip.

---

## 6. Rekomendasi Algoritma untuk Dataset Ini

Rekomendasi disusun berdasarkan **karakteristik data**: (1) numerik kontinu, (2) deret waktu dengan autokorelasi tinggi, (3) tidak berlabel, sehingga label harus dibuat dari standar WHO, (4) setelah agregasi harian jumlahnya **kecil (221 sampel)**, (5) distribusi menceng dengan episode ekstrem.

### 6.1 Tabel rekomendasi

| Prioritas | Algoritma | Tugas | Alasan cocok | Status |
|---|---|---|---|---|
| ⭐ 1 | **Decision Tree (CART + pruning)** | Klasifikasi kategori WHO | Hasilnya bisa dibaca sebagai aturan IF–THEN, tidak butuh scaling, cocok untuk data kecil, mudah dijelaskan | ✅ Selesai (akurasi 0,733) |
| ⭐ 2 | **Random Forest** | Klasifikasi (pembanding) | Ensemble banyak pohon yang mengurangi varians/overfitting, umumnya lebih akurat dari satu pohon | ✅ Sebagai pembanding (akurasi 0,756) |
| ⭐ 3 | **Hierarchical Clustering (Ward)** | Clustering pola harian | Tidak perlu menentukan k di awal, dendrogram bisa dibaca, cocok untuk n kecil (221) | ✅ Selesai (silhouette 0,35) |
| 4 | **K-Means** | Clustering (pembanding) | Cepat dan sederhana, bagus untuk validasi silang hasil Ward | ✅ Ada (`kmeans_benowo.py`) |
| 5 | **Isolation Forest** | Deteksi anomali | Tidak perlu label dan efektif untuk episode polusi ekstrem | 💡 Disarankan sebagai tambahan |
| 6 | **Regresi/forecasting berbasis lag** (RF Regressor, ARIMA/SARIMA) | Prediksi nilai PM2.5 ke depan | Memanfaatkan autokorelasi | 💡 Opsional, wajib dibandingkan dengan baseline persistence |
| ✗ | KNN | Klasifikasi | Sensitif skala dan fitur tidak relevan, hasilnya paling buruk (akurasi 0,556) | Hanya pembanding |
| ✗ | Naive Bayes | Klasifikasi | Mengasumsikan fitur saling **independen**, padahal PM10–CO2–suhu–kelembapan berkorelasi kuat | Tidak disarankan |
| ✗ | Apriori/FP-Growth | Asosiasi | Butuh data transaksi/kategorikal, sedangkan data kita kontinu sehingga harus dibinning dulu dan banyak informasi hilang | Tidak disarankan |
| ✗ | LSTM/Deep Learning | Forecasting | Butuh data sangat banyak; 221 hari/±5.500 jam terlalu sedikit dan rawan overfitting, sulit dijelaskan | Tidak disarankan |

### 6.2 Rekomendasi utama (yang dipertahankan di depan dosen)

> **Algoritma utama: Decision Tree (CART) dengan Cost-Complexity Pruning**, didukung **Hierarchical Clustering (Ward)** untuk eksplorasi pola, dan **Random Forest** sebagai pembanding.

Alasannya:
1. **Interpretabilitas.** Untuk isu kesehatan publik, aturan seperti *"jika rata-rata PM10 harian > 95,5 maka Sangat Buruk"* jauh lebih berguna bagi pengambil kebijakan daripada model kotak hitam.
2. **Kesesuaian dengan ukuran data.** Dengan 221 sampel, model sederhana yang dipangkas lebih aman dari overfitting.
3. **Kombinasi deskriptif + prediktif.** Clustering menjawab "pola apa yang ada", sedangkan klasifikasi menjawab "bisa diprediksi atau tidak".
4. **Random Forest hanya sedikit lebih baik** (0,756 vs 0,733) dan kehilangan kemampuan dibaca sebagai aturan. *Trade-off* ini sengaja kita pilih.

### 6.3 Eksperimen tambahan yang sudah dicoba (bahan diskusi)
- **Peramalan PM2.5 1 jam ke depan:** Random Forest dengan fitur lag (1, 2, 3, 24 jam) + cuaca menghasilkan **MAE 9,32 µg/m³**, sedangkan *baseline persistence* ("nilai jam depan = nilai jam ini") menghasilkan **MAE 9,27**. Artinya, untuk horizon 1 jam, model ML **tidak lebih baik** dari tebakan paling sederhana. Pelajarannya: **selalu bandingkan dengan baseline.**
- **Isolation Forest** (kontaminasi 1%) menemukan **56 jam anomali**, dan **27 di antaranya di bulan Juli** serta 16 di Juni, dengan rata-rata PM2.5 ±362 µg/m³. Ini konsisten dengan episode polusi ekstrem di kawasan TPA.

---

## 7. Teori Clustering (Unsupervised)

### 7.1 Konsep dasar
Clustering mengelompokkan objek sehingga **kemiripan di dalam kelompok tinggi (kohesi)** dan **kemiripan antar kelompok rendah (separasi)**. Kemiripan diukur dengan **jarak**, misalnya Euclidean: `d(a,b) = √Σ(aᵢ − bᵢ)²`.

### 7.2 Partitional vs hierarchical
| | K-Means (partitional) | Hierarchical (agglomerative) |
|---|---|---|
| Cara kerja | Pilih k pusat, lalu iterasi assign–update | Mulai dari tiap titik sebagai klaster sendiri, lalu gabungkan yang terdekat secara berulang |
| Perlu k di awal? | Ya | Tidak, k dipilih dengan memotong dendrogram |
| Hasil | Satu partisi | Dendrogram (pohon penggabungan) |
| Kompleksitas | Cepat, O(n·k·iterasi) | Lebih lambat, O(n²) memori; tidak masalah untuk n = 221 |
| Kelemahan | Hasil bergantung inisialisasi, mengasumsikan klaster bulat | Penggabungan tidak bisa dibatalkan |

**Algoritma K-Means:** (1) pilih k centroid awal (k-means++), (2) tiap titik masuk ke centroid terdekat, (3) centroid dihitung ulang sebagai rata-rata anggota, (4) ulangi sampai stabil. Yang diminimalkan adalah **SSE/inertia** = Σ jarak² titik ke centroidnya.

**Metode linkage (hierarchical):** single (jarak terdekat), complete (jarak terjauh), average (rata-rata), dan **Ward**, yang menggabungkan dua klaster dengan **kenaikan varians internal paling kecil**. Ward dipilih karena cenderung menghasilkan klaster yang kompak dan seimbang.

### 7.3 Evaluasi clustering (validasi internal, tanpa label)
| Metrik | Rumus inti | Interpretasi |
|---|---|---|
| **Silhouette** | `s = (b − a) / max(a, b)`, dengan a = jarak rata-rata ke klaster sendiri dan b = jarak rata-rata ke klaster terdekat lain | −1 s/d 1. >0,7 kuat; 0,5–0,7 wajar; **0,26–0,5 lemah**; <0,25 tidak ada struktur |
| **Davies-Bouldin** | rata-rata rasio (sebaran dalam klaster / jarak antar klaster) | makin kecil makin baik |
| **Calinski-Harabasz** | rasio varians antar-klaster / dalam-klaster | makin besar makin baik |
| **Cophenetic correlation** | korelasi jarak asli vs jarak di dendrogram | makin dekat 1, dendrogram makin setia pada data |
| **Elbow method** | plot SSE terhadap k | pilih k di "siku" kurva |

### 7.4 Makna hasil clustering project ini
Ward + k = 3 menghasilkan klaster **Bersih (59 hari, PM2.5 ±25)**, **Sedang (107 hari, ±42)**, dan **Tercemar (55 hari, ±64)**, dengan silhouette = **0,3506**.
Interpretasi jujur: data kualitas udara bersifat **kontinum** (polusi naik-turun bertahap), bukan kelompok yang terpisah tegas. Jadi klaster berguna sebagai **profil deskriptif**, tetapi batasnya tidak tajam. Ini **temuan yang sah**, bukan kegagalan.

---

## 8. Teori Klasifikasi (Supervised)

### 8.1 Decision Tree
Pohon keputusan memecah data secara rekursif. Di tiap node dipilih **satu fitur dan satu ambang** yang paling "memurnikan" kelas di cabang anaknya. Algoritmanya: **ID3** (entropy, fitur kategorikal), **C4.5** (gain ratio, bisa fitur kontinu), dan **CART** (Gini, split biner). **scikit-learn memakai CART.**

**Ukuran ketidakmurnian (impurity):**
- **Entropy:** `H(S) = −Σ pᵢ log₂ pᵢ`. Nilainya 0 jika semua sampel satu kelas, dan maksimal jika kelas tercampur rata.
- **Gini:** `G(S) = 1 − Σ pᵢ²`. Maknanya serupa, tapi lebih cepat dihitung.
- **Information Gain:** `IG = H(induk) − Σ (|Sⱼ|/|S|)·H(Sⱼ)`. Split terbaik adalah yang IG-nya terbesar.

**Overfitting dan pruning:**
Pohon yang dibiarkan tumbuh penuh akan "menghafal" data latih (setiap daun berisi 1 sampel), sehingga akurasi latih 100% tetapi akurasi uji buruk.
- *Pre-pruning*: membatasi `max_depth`, `min_samples_leaf`, dan sejenisnya sejak awal.
- *Post-pruning*: **Cost-Complexity Pruning**, yaitu meminimalkan `R_α(T) = R(T) + α·|T|`, dengan R = error, |T| = jumlah daun, dan α = penalti kompleksitas. α terbaik dipilih lewat cross-validation.

### 8.2 Random Forest (ensemble)
- **Bagging (bootstrap aggregating):** latih banyak pohon, masing-masing pada sampel bootstrap (acak dengan pengembalian).
- **Random subspace:** di setiap split hanya sebagian fitur acak yang dipertimbangkan, sehingga pohon-pohonnya tidak seragam.
- Prediksi akhir ditentukan dengan **voting mayoritas**. Hasilnya **varians turun** dan overfitting berkurang, tetapi interpretabilitas berkurang.

### 8.3 KNN (k-Nearest Neighbors)
Model *lazy learner*: tidak ada tahap pelatihan, sampel baru langsung diberi kelas mayoritas dari k tetangga terdekat. Model ini **wajib di-scaling** dan rentan terhadap fitur yang tidak relevan (*curse of dimensionality*). Itu menjelaskan kenapa hasilnya terendah di project ini.

### 8.4 Bias–variance trade-off
- **Bias tinggi** (model terlalu sederhana) menyebabkan *underfitting*.
- **Varians tinggi** (model terlalu kompleks) menyebabkan *overfitting*.
- Pruning dan ensemble adalah dua cara mencari titik seimbang: pruning menurunkan varians dengan menyederhanakan model, sedangkan RF menurunkan varians dengan merata-rata banyak model.

---

## 9. Teori Evaluasi Model

### 9.1 Skema pembagian data
| Skema | Penjelasan | Di project |
|---|---|---|
| **Hold-out (train/test split)** | Data dibagi, misalnya 80% latih dan 20% uji | 176 latih / 45 uji hari |
| **Stratified split** | Proporsi kelas di latih dan uji dibuat sama | Dipakai (`stratify=y`) |
| **K-Fold Cross-Validation** | Data dibagi k bagian; bergantian 1 bagian jadi validasi | `StratifiedKFold(5)` untuk tuning |
| **Split kronologis** | Latih pada masa lalu, uji pada masa depan | Uji ketahanan (akurasi 0,60) |
| **Grid Search** | Mencoba semua kombinasi hyperparameter dengan CV | `GridSearchCV` |

**Penting:** data uji **tidak boleh** dipakai untuk memilih hyperparameter. Kalau dipakai, evaluasinya jadi bias optimis.

### 9.2 Confusion matrix dan metrik
|  | Prediksi Positif | Prediksi Negatif |
|---|---|---|
| **Aktual Positif** | TP | FN |
| **Aktual Negatif** | FP | TN |

| Metrik | Rumus | Makna |
|---|---|---|
| Accuracy | (TP+TN)/total | Proporsi prediksi benar |
| Precision | TP/(TP+FP) | Dari yang diprediksi kelas X, berapa yang benar |
| Recall (sensitivity) | TP/(TP+FN) | Dari yang benar-benar kelas X, berapa yang tertangkap |
| F1-score | 2·P·R/(P+R) | Rata-rata harmonik precision & recall |
| Macro average | rata-rata metrik per kelas | Semua kelas dianggap setara |
| Weighted average | rata-rata berbobot jumlah sampel | Mengikuti proporsi kelas |
| Balanced accuracy | rata-rata recall per kelas | Adil untuk kelas tidak seimbang |

**Dalam konteks kesehatan**, **recall kelas "Sangat Buruk"** paling penting, karena gagal mendeteksi hari berbahaya (FN) lebih fatal daripada alarm palsu (FP). Hasil project ini: recall Sangat Buruk = 0,85 dan precision = 1,00.

### 9.3 Baseline
Model **wajib dibandingkan dengan baseline**. Baseline mayoritas (selalu menebak kelas terbanyak) mendapat akurasi **0,289**, sedangkan Decision Tree **0,733**. Ini membuktikan model benar-benar belajar sesuatu.

---

## 10. Teori Pendukung: Anomali dan Peramalan Deret Waktu

### 10.1 Deteksi anomali
- **Statistik:** z-score > 3 atau aturan IQR (`< Q1 − 1,5·IQR` atau `> Q3 + 1,5·IQR`).
- **Isolation Forest:** membangun pohon acak yang memotong data secara acak. **Titik anomali lebih cepat terisolasi** (jalurnya pendek), sehingga panjang jalur rata-rata yang pendek menandakan anomali. Kelebihannya: tidak perlu label, efisien, dan bisa multivariat.
- Manfaatnya di dataset ini adalah mendeteksi episode polusi ekstrem (Juni–Juli) dan membedakannya dari error sensor.

### 10.2 Peramalan deret waktu
- **Komponen deret waktu:** tren, musiman (harian/mingguan/tahunan), siklus, dan residu/noise.
- **Autokorelasi (ACF):** korelasi suatu deret dengan dirinya sendiri yang digeser (lag). PM2.5 per jam: lag-1 = 0,72 dan lag-24 = 0,37, artinya ada pola harian.
- **Stasioneritas:** mean dan varians konstan terhadap waktu, yang menjadi syarat ARIMA (diuji dengan ADF test).
- **Model:** ARIMA/SARIMA (statistik klasik), atau model ML dengan fitur lag (Random Forest/XGBoost Regressor).
- **Baseline persistence/naive:** ŷₜ₊₁ = yₜ. Pada data dengan autokorelasi tinggi, baseline ini sangat sulit dikalahkan untuk horizon pendek, seperti terlihat di [§6.3](#63-eksperimen-tambahan-yang-sudah-dicoba-bahan-diskusi).
- **Metrik regresi:** MAE = rata-rata |y − ŷ|; RMSE = √rata-rata (y − ŷ)² (lebih menghukum error besar); R².

---

## 11. Jebakan Metodologis yang Harus Kamu Pahami

> Bagian ini yang paling sering ditanyakan dosen. Kalau kamu bisa menjelaskannya sendiri, itu menunjukkan kamu benar-benar paham.

### 11.1 Data leakage (kebocoran informasi)
**Definisi:** model mendapat informasi yang tidak akan tersedia saat prediksi nyata, atau informasi yang "membocorkan" jawaban.
- **AQI US/CN** dihitung langsung dari PM2.5. Kalau dipakai untuk memprediksi kategori PM2.5, itu sama dengan menyontek, jadi **dibuang**.
- **PM1** berkorelasi 1,00 dengan PM2.5, jadi juga **dibuang**.
- **PM10** (ρ = 0,96) masih dipakai. Ini harus diakui terang-terangan: model sebenarnya mempelajari **hubungan PM10 dengan PM2.5**. Bukti dari **ablation study**: tanpa fitur PM10 akurasi turun dari **0,733 ke 0,378**. Jadi model ini lebih tepat disebut *"pengklasifikasi kategori PM2.5 dari PM10 dan cuaca"*, berguna misalnya bila sensor PM2.5 rusak tetapi sensor PM10 berfungsi, dan **bukan** model peramal.

### 11.2 Autokorelasi dan split acak
Hari-hari yang berurutan mirip (autokorelasi harian 0,60). Pada split **acak**, hari "kemarin" bisa masuk data latih dan hari "ini" masuk data uji, sehingga model terlihat lebih pintar dari kenyataannya. Karena itu project ini juga melakukan **split kronologis**, dan akurasinya turun ke **0,60**. Angka 0,60 inilah estimasi yang lebih jujur untuk kinerja di masa depan.

### 11.3 Data kecil
221 sampel dengan 45 data uji berarti satu prediksi salah menggeser akurasi sekitar **2,2%**. Selisih RF vs DT (0,756 vs 0,733) hanya **1 hari** berbeda, jadi **tidak bisa disebut signifikan**.

### 11.4 Ketidakseimbangan kelas
Kelas "Baik" paling sedikit (6 di data uji). Ini ditangani dengan *stratified split*, metrik *macro/balanced*, dan bisa juga dengan `class_weight='balanced'`.

### 11.5 Korelasi bukan kausalitas
Suhu tinggi berkorelasi dengan PM rendah, tetapi bukan suhu yang "membersihkan" udara. Mekanismenya adalah **dispersi vertikal** (lapisan batas atmosfer naik saat siang). Data mining menemukan **asosiasi**, sedangkan penjelasan kausal butuh teori domain.

---

## 12. Ringkasan Hasil Project Saat Ini

| Analisis | Metrik kunci | Interpretasi |
|---|---|---|
| Hierarchical (Ward, k=3) | Silhouette 0,351 · DBI 0,949 · CH 186 · Cophenetic 0,638 | Struktur lemah tapi bermakna: 3 profil hari (Bersih/Sedang/Tercemar) |
| Decision Tree (split acak) | Akurasi 0,733 · F1-macro 0,729 | Jauh di atas baseline (0,289) |
| Decision Tree (kronologis) | Akurasi 0,600 · F1-macro 0,555 | Estimasi realistis untuk masa depan |
| Random Forest | Akurasi 0,756 · F1-macro 0,766 | Sedikit lebih baik, tapi tidak bisa dibaca sebagai aturan |
| KNN (k=7) | Akurasi 0,556 | Terburuk, sensitif terhadap fitur |
| Ablasi tanpa PM10 | Akurasi 0,378 | PM10 adalah fitur dominan |
| Isolation Forest (tambahan) | 56 jam anomali, 48% di Juli | Mengonfirmasi episode polusi ekstrem |
| Forecast 1 jam (tambahan) | MAE RF 9,32 vs persistence 9,27 | ML tidak mengalahkan baseline naive |
| Decision Tree prediksi besok (H+1) | Akurasi 0,349 vs persistence 0,395 | Belum mengalahkan baseline; butuh data cuaca eksternal (detail: `PENJELASAN_DECISION_TREE_BENOWO.md` §11) |

**Aturan final pohon keputusan (sudah dipangkas):**
```
pm10_mean ≤ 52,8          → Baik
52,8 < pm10_mean ≤ 67,2   → Sedang
67,2 < pm10_mean ≤ 95,5   → Buruk
pm10_mean > 95,5          → Sangat Buruk
```

**Insight utama (yang "ditambang"):**
1. Polusi PM2.5 di Benowo rata-rata **di atas pedoman WHO** (median 35 µg/m³, padahal pedoman harian WHO 15 µg/m³).
2. Ada **pola harian yang konsisten**: puncak pagi pukul 06–07, terendah siang pukul 12–14. Rekomendasi praktisnya, aktivitas luar ruang lebih aman di siang hari.
3. Ada **pola musiman**: musim hujan lebih bersih, sedangkan Juni–Juli mengalami episode ekstrem.
4. PM10 harian bisa menjadi **proksi** yang baik untuk kategori PM2.5.

---

## 13. Latihan Tanya-Jawab dengan Dosen

**T: Kenapa datanya tidak langsung dipakai per 15 menit?**
J: Data 15-menit punya noise tinggi, interval yang tidak seragam, dan autokorelasi sangat kuat. Agregasi harian sesuai dengan standar WHO yang berbasis rata-rata 24 jam, dan membuat setiap sampel merepresentasikan "satu hari".

**T: Dataset tidak punya label, bagaimana bisa supervised?**
J: Label dibuat dari pengetahuan domain, yaitu ambang WHO 2021 terhadap rata-rata PM2.5 harian. Kami sengaja **tidak** memakai hasil clustering sebagai label, karena itu akan jadi penalaran melingkar.

**T: Kalau labelnya dari PM2.5, kenapa tidak langsung pakai PM2.5 saja?**
J: Betul, kolom PM2.5 dikeluarkan dari fitur supaya tidak bocor. Model memprediksi kategori PM2.5 dari sensor lain. Kami juga mengakui PM10 sangat berkorelasi dengan PM2.5, dan ablation study menunjukkan ketergantungan model pada PM10.

**T: Silhouette 0,35 itu jelek, kan?**
J: Termasuk kategori "struktur lemah tapi bisa jadi nyata" (Kaufman & Rousseeuw). Ini wajar untuk fenomena kontinu seperti polusi udara. Klaster tetap berguna sebagai profil deskriptif, dan karena itulah kami melanjutkan ke pendekatan supervised.

**T: Kenapa Decision Tree, bukan Random Forest yang lebih akurat?**
J: Selisihnya hanya 1 dari 45 hari uji, jadi tidak signifikan. Decision Tree menghasilkan aturan eksplisit yang bisa langsung dipakai pengambil kebijakan. Untuk data kecil, model yang dipangkas juga lebih stabil.

**T: Kenapa nilai 1798 dibuang? Bukannya itu justru polusi tinggi?**
J: Nilai 1798/2000 adalah **batas atas jangkauan sensor** (saturasi). Nilai aslinya tidak diketahui (bisa jauh lebih tinggi). Angka yang berulang persis sama menunjukkan artefak alat. Kami menandainya sebagai missing, bukan menghapus harinya.

**T: Bagaimana kamu tahu modelnya tidak overfitting?**
J: (1) Ada cost-complexity pruning yang α-nya dipilih dengan 5-fold CV, (2) data uji terpisah dan tidak dipakai saat tuning, (3) ada uji kronologis, (4) ada perbandingan dengan baseline.

**T: Kenapa scaling dipakai di clustering tapi tidak di decision tree?**
J: Clustering berbasis jarak, jadi fitur berskala besar akan mendominasi. Decision tree membandingkan ambang per fitur secara terpisah, sehingga skala tidak berpengaruh.

**T: Apa pengembangan selanjutnya?**
J: Deteksi anomali (Isolation Forest) untuk sistem peringatan dini, peramalan dengan horizon lebih panjang (misalnya 24 jam ke depan) yang dibandingkan dengan baseline persistence, serta menambah data cuaca eksternal (angin, curah hujan) yang secara fisika sangat memengaruhi dispersi polutan.

---

## 14. Glosarium

| Istilah | Arti singkat |
|---|---|
| KDD | Proses lengkap penemuan pengetahuan dari data |
| EDA | Exploratory Data Analysis, eksplorasi awal dengan statistik & grafik |
| Feature / atribut | Kolom input model |
| Label / target / kelas | Kolom yang ingin diprediksi |
| Feature engineering | Membuat fitur baru dari data mentah |
| Saturasi sensor | Nilai mentok di batas maksimum alat |
| Interpolasi | Mengisi nilai hilang berdasarkan nilai di sekitarnya |
| Resampling | Mengubah resolusi waktu (15 menit → jam → hari) |
| Z-score | Standardisasi ke mean 0, std 1 |
| Dendrogram | Diagram pohon hasil hierarchical clustering |
| Linkage | Cara mengukur jarak antar klaster |
| Silhouette | Ukuran kualitas klaster (−1 s/d 1) |
| Impurity (Gini/Entropy) | Ukuran ketidakmurnian kelas di node pohon |
| Pruning | Memangkas pohon agar tidak overfitting |
| Hyperparameter | Pengaturan model yang ditentukan sebelum pelatihan (max_depth, α) |
| Cross-validation | Evaluasi bergilir pada beberapa lipatan data |
| Overfitting | Model hafal data latih, gagal di data baru |
| Data leakage | Informasi jawaban bocor ke fitur |
| Ablation study | Menghapus fitur untuk melihat pengaruhnya |
| Baseline | Model paling sederhana sebagai pembanding minimum |
| Ensemble | Gabungan banyak model (misal Random Forest) |
| Autokorelasi | Korelasi data dengan dirinya sendiri di waktu sebelumnya |
| Persistence | Baseline peramalan: nilai berikutnya = nilai sekarang |
| Isolation Forest | Algoritma deteksi anomali berbasis isolasi acak |

---

*Referensi utama:* Han, Kamber & Pei, *Data Mining: Concepts and Techniques* (3rd ed.); Tan, Steinbach & Kumar, *Introduction to Data Mining*; Fayyad dkk. (1996) *From Data Mining to Knowledge Discovery*; Kaufman & Rousseeuw (1990) *Finding Groups in Data*; Breiman dkk. (1984) *Classification and Regression Trees*; Breiman (2001) *Random Forests*; Liu dkk. (2008) *Isolation Forest*; WHO (2021) *Global Air Quality Guidelines*.
