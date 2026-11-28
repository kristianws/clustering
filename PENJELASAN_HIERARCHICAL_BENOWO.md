# Penjelasan Lengkap: Hierarchical Clustering Kualitas Udara Benowo

**File kode:** `hierarchical_benowo.py`
**Dataset:** `AirQuality_Benowo_xv6vmsv.csv`
**Metode:** Agglomerative Hierarchical Clustering (Ward linkage)
**Hasil akhir:** 221 hari terbagi menjadi **3 klaster** — *Bersih* (59 hari), *Sedang* (107 hari), *Tercemar* (55 hari)

---

## Daftar Isi

1. [Ringkasan Singkat](#1-ringkasan-singkat)
2. [Mengenal Dataset](#2-mengenal-dataset)
3. [Landasan Teori](#3-landasan-teori)
   - 3.1 [Clustering dan Unsupervised Learning](#31-clustering-dan-unsupervised-learning)
   - 3.2 [Hierarchical Clustering: Agglomerative vs Divisive](#32-hierarchical-clustering-agglomerative-vs-divisive)
   - 3.3 [Matriks Jarak dan Metrik Jarak](#33-matriks-jarak-dan-metrik-jarak)
   - 3.4 [Metode Linkage](#34-metode-linkage)
   - 3.5 [Dendrogram](#35-dendrogram)
   - 3.6 [Kenapa Perlu Transformasi Log dan Standardisasi](#36-kenapa-perlu-transformasi-log-dan-standardisasi)
   - 3.7 [Evaluasi Kualitas Klaster](#37-evaluasi-kualitas-klaster)
   - 3.8 [PCA untuk Visualisasi](#38-pca-untuk-visualisasi)
   - 3.9 [Parameter Kualitas Udara](#39-parameter-kualitas-udara)
4. [Peta Alur Pipeline](#4-peta-alur-pipeline)
5. [Penjelasan Tiap Tahap Kode](#5-penjelasan-tiap-tahap-kode)
6. [Hasil dan Interpretasi](#6-hasil-dan-interpretasi)
7. [Validitas, Keterbatasan, dan Pertanyaan yang Mungkin Muncul](#7-validitas-keterbatasan-dan-pertanyaan-yang-mungkin-muncul)
8. [Cara Menjalankan](#8-cara-menjalankan)
9. [Daftar Output](#9-daftar-output)

---

## 1. Ringkasan Singkat

Data sensor kualitas udara Benowo beresolusi 15 menit tidak bisa langsung di-cluster karena:

- satu baris = satu **pengukuran 15 menit**, bukan satu unit analisis yang bermakna;
- data punya **lubang waktu** (sensor mati beberapa hari);
- ada **nilai saturasi sensor** (1798 dan 2000) yang bukan nilai sebenarnya;
- skala antar variabel berbeda jauh (µg/m³ vs ppm);
- distribusi PM2.5 sangat menceng ke kanan.

Karena itu pipeline disusun bertahap: **cleaning → resampling per jam → deteksi saturasi → agregasi harian → transformasi → clustering → evaluasi → visualisasi**.

Unit analisis yang dipilih adalah **hari**, dengan 3 fitur pencemar: rata-rata harian PM2.5, PM10, dan CO2. Hasilnya:

| Klaster | Nama | Jumlah hari | PM2.5 rata-rata (µg/m³) | PM10 (µg/m³) | CO2 (ppm) |
|---|---|---|---|---|---|
| 1 | Bersih | 59 (26,7%) | 25,25 | 49,44 | 426,34 |
| 2 | Sedang | 107 (48,4%) | 41,95 | 78,85 | 426,03 |
| 3 | Tercemar | 55 (24,9%) | 63,63 | 115,62 | 441,63 |

Metrik evaluasi akhir: **Silhouette = 0,3506**, **Davies-Bouldin = 0,9494**, **Calinski-Harabasz = 186,05**, **Cophenetic correlation = 0,6375**.

---

## 2. Mengenal Dataset

### 2.1 Struktur data

| Aspek | Nilai |
|---|---|
| Jumlah baris | 21.756 |
| Jumlah kolom | 13 |
| Resolusi waktu | 15 menit (mayoritas), sebagian 30/45/60 menit |
| Periode | 1 Januari 2025 00:01 – 20 September 2025 07:43 |
| Perangkat | AirVisual Pro, ID `xv6vmsv`, zona `Asia/Jakarta UTC+07:00` |
| Lokasi | Benowo, Surabaya (kawasan TPA Benowo) |

Kolom asli:

```
Source, Device timezone, Datetime_start, Datetime_end, AQI US, AQI CN,
PM2.5 (ug/m3), PM10 (ug/m3), PM1 (ug/m3), CO2 (ppm),
Temperature (Celsius), Temperature (Fahrenheit), Humidity (%)
```

### 2.2 Temuan kualitas data (hasil pemeriksaan awal)

Ini bagian penting: **setiap temuan di bawah ini punya konsekuensi metodologis** dan ditangani di tahap tertentu.

| Temuan | Jumlah | Konsekuensi |
|---|---|---|
| Timestamp duplikat | 3 | Harus dibuang agar 1 waktu = 1 observasi |
| Kolom konstan (`Source`, `Device timezone`) | 2 kolom | Tidak informatif, dibuang |
| `Datetime_end` identik dengan `Datetime_start` | 100% | Duplikat, dibuang |
| `Temperature (Fahrenheit)` = konversi linear Celsius | 1 kolom | Duplikat, dibuang |
| `AQI US` / `AQI CN` adalah **turunan** dari PM2.5 | 2 kolom | Dibuang (redundansi / kebocoran informasi) |
| `PM1` hampir identik dengan PM2.5 (korelasi > 0,99) | 1 kolom | Dibuang (multikolinearitas) |
| Bacaan mentok batas alat: PM2.5 = 1798, PM10 = 2000 | 88 bacaan | Ditandai *missing* (saturasi sensor) |
| Jam tanpa data | 759 dari 6.296 | Interpolasi hanya untuk celah ≤ 2 jam |
| Hari dengan 24 jam lengkap | 221 dari 263 | Hanya hari lengkap yang dipakai |
| Nilai negatif / PM10 < PM2.5 | 0 | Data konsisten secara fisika |

### 2.3 Kenapa nilai 1798 dan 2000 dibuang?

Perhatikan cuplikan data berikut:

```
2025-07-10 13:43  PM2.5=1798  PM10=2000
2025-07-10 14:28  PM2.5=1798  PM10=2000
2025-07-10 15:43  PM2.5=1798  PM10=2000
```

Angka **persis sama** berulang-ulang, dan PM1 juga 1798. Ini ciri khas **sensor saturasi**: alat mencapai batas atas jangkauannya lalu "mentok" di angka maksimum. Nilai sebenarnya bisa jauh lebih tinggi, tapi yang terekam hanya batas alat. Kalau angka ini dibiarkan, ia akan:

- menarik centroid klaster secara berlebihan,
- membuat jarak Euclidean antar hari didominasi beberapa hari saja,
- menghasilkan klaster "outlier" yang sebenarnya artefak alat, bukan fenomena udara.

Karena itu nilai tersebut diubah menjadi `NaN` **sebelum** resampling, sehingga jam yang seluruhnya saturasi otomatis tidak dihitung.

> Catatan: ini berbeda dengan membuang hari. Hari yang sebagian jamnya saturasi masih bisa dipakai jika setelah itu tersisa 24 jam valid.

---

## 3. Landasan Teori

### 3.1 Clustering dan Unsupervised Learning

Clustering adalah teknik *unsupervised learning*: tidak ada label jawaban benar, algoritma hanya diberi data dan diminta menemukan kelompok alami. Tujuannya **memaksimalkan kemiripan di dalam klaster** dan **memaksimalkan perbedaan antar klaster** (*high intra-cluster similarity, low inter-cluster similarity*).

Berbeda dengan klasifikasi, hasil clustering tidak bisa "salah" secara mutlak — yang bisa dinilai adalah:

1. apakah kelompoknya **stabil** (tidak berubah drastis jika data diacak sedikit),
2. apakah kelompoknya **terpisah secara terukur** (indeks validitas),
3. apakah kelompoknya **bermakna secara domain** (bisa dijelaskan).

Ketiga hal ini yang diperiksa di Tahap 7 dan 9.

### 3.2 Hierarchical Clustering: Agglomerative vs Divisive

Ada dua arah:

| | Agglomerative (bottom-up) | Divisive (top-down) |
|---|---|---|
| Awal | Setiap objek = 1 klaster | Semua objek = 1 klaster |
| Langkah | Gabungkan 2 klaster terdekat | Pisahkan klaster terbesar |
| Berhenti | Tersisa 1 klaster | Tiap objek sendiri |
| Kompleksitas | O(n² log n) – O(n³) | O(2ⁿ) |
| Dipakai di sini | ✅ | ❌ |

**Algoritma agglomerative** (yang dipakai skrip ini, lewat `scipy.cluster.hierarchy.linkage`):

```
1. Hitung matriks jarak antar semua pasangan objek  (n × n)
2. Anggap setiap objek sebagai klaster tunggal
3. Ulangi sampai tersisa 1 klaster:
   a. cari pasangan klaster dengan jarak terkecil
   b. gabungkan keduanya menjadi klaster baru
   c. perbarui jarak klaster baru ke semua klaster lain (sesuai linkage)
4. Simpan riwayat penggabungan -> inilah dendrogram
```

Karena seluruh riwayat disimpan, kita **tidak perlu menentukan jumlah klaster di awal**. Kita bisa memotong dendrogram di ketinggian berbeda dan membandingkan hasilnya. Inilah keunggulan utama hierarchical clustering dibanding K-Means, dan alasan metode ini cocok untuk eksplorasi data.

### 3.3 Matriks Jarak dan Metrik Jarak

Inti hierarchical clustering adalah **jarak**. Untuk dua vektor $x$ dan $y$ berdimensi $p$:

**Euclidean (dipakai di sini):**

$$d(x,y) = \sqrt{\sum_{i=1}^{p}(x_i - y_i)^2}$$

Dipilih karena datanya kontinu, sudah terstandarisasi, dan Ward linkage memang didefinisikan untuk jarak Euclidean (Ward meminimalkan kenaikan *sum of squares*, yang berakar pada jarak kuadrat Euclidean).

Metrik lain yang ada di SciPy dan kapan dipakai:

| Metrik | Rumus | Kapan cocok |
|---|---|---|
| Manhattan | $\sum \lvert x_i-y_i \rvert$ | data dengan outlier, lebih robust |
| Cosine | $1 - \frac{x\cdot y}{\lVert x\rVert\lVert y\rVert}$ | data teks/frekuensi, peduli arah bukan besar |
| Correlation | $1 - r_{xy}$ | peduli **pola**, bukan level |

> **Catatan penting:** `scipy` menyimpan matriks jarak sebagai *condensed distance matrix* — hanya segitiga atas, berisi $n(n-1)/2$ nilai. Untuk 221 hari itu 24.310 nilai, bukan 48.841. Ini yang dikembalikan `pdist()`.

### 3.4 Metode Linkage

Saat dua klaster digabung, jarak klaster baru ke klaster lain harus didefinisikan ulang. Ada empat cara utama:

**a) Single linkage (nearest neighbor)**

$$d(A,B) = \min_{a \in A,\, b \in B} d(a,b)$$

Cenderung membentuk klaster memanjang (*chaining*). Satu rantai titik yang saling berdekatan bisa menyatukan dua kelompok yang sebenarnya jauh. Pada data ini hasilnya ekstrem: potong k=3 → ukuran `1-1-219` (219 hari menempel jadi satu).

**b) Complete linkage (farthest neighbor)**

$$d(A,B) = \max_{a \in A,\, b \in B} d(a,b)$$

Kebalikan single: menghasilkan klaster kompak, tapi sangat sensitif terhadap outlier (satu titik jauh bisa menghalangi penggabungan).

**c) Average linkage (UPGMA)**

$$d(A,B) = \frac{1}{\lvert A\rvert \lvert B\rvert}\sum_{a \in A}\sum_{b \in B} d(a,b)$$

Kompromi antara single dan complete. Sering punya cophenetic correlation tinggi, tetapi tetap rawan singleton pada data dengan pencilan.

**d) Ward (dipakai di sini)**

Ward tidak memakai jarak antar titik, melainkan **kenaikan varians** (*error sum of squares*) jika dua klaster digabung:

$$\Delta(A,B) = \frac{n_A n_B}{n_A + n_B}\,\lVert \bar{x}_A - \bar{x}_B \rVert^2$$

Algoritma memilih pasangan dengan $\Delta$ terkecil. Efeknya: klaster yang terbentuk **bulat, kompak, dan seimbang ukurannya** — persis yang dibutuhkan untuk interpretasi.

> Ward **hanya valid untuk jarak Euclidean**. Karena itu di kode selalu ditulis `linkage(X, method="ward", metric="euclidean")`.

**Perbandingan pada data ini** (Tahap 6, potong k=3):

| Linkage | Cophenetic corr | Ukuran klaster (k=3) | Catatan |
|---|---|---|---|
| average | 0,6761 | 1 – 50 – 170 | ada singleton, tidak interpretatif |
| **ward** | **0,6375** | **55 – 59 – 107** | **seimbang, dipakai** |
| single | 0,5126 | 1 – 1 – 219 | chaining parah |
| complete | 0,4711 | 11 – 105 – 105 | cukup baik, tapi cophenetic rendah |

Perhatikan: average punya cophenetic **lebih tinggi** daripada Ward, tetapi hasilnya menyisakan klaster berisi **1 hari**. Inilah contoh bahwa satu angka evaluasi tidak boleh dipercaya sendirian — nilai bagus bisa berasal dari struktur yang tidak berguna.

### 3.5 Dendrogram

Dendrogram adalah diagram pohon yang merekam seluruh riwayat penggabungan:

- **sumbu Y** = jarak/ketinggian saat dua klaster bergabung (makin tinggi = makin tidak mirip),
- **sumbu X** = objek (di sini: hari),
- **garis horizontal** yang menghubungkan dua cabang = satu penggabungan.

**Cara memotong:** tarik garis horizontal pada ketinggian $h$. Jumlah cabang vertikal yang terpotong = jumlah klaster.

Kode menghitung ketinggian potong otomatis:

```python
n = Z.shape[0] + 1                                   # jumlah objek
tinggi_potong = (Z[n - k - 1, 2] + Z[n - k, 2]) / 2  # titik tengah antara
                                                     # penggabungan ke-(n-k) dan berikutnya
```

Dengan `n = 221` dan `k = 3`: `n-k = 218`, sehingga

```
tinggi_potong = (Z[217, 2] + Z[218, 2]) / 2 = (9,159 + 16,528) / 2 = 12,84
```

Angka 12,84 inilah garis merah putus-putus pada `03_dendrogram.png`. Memotong di situ menghasilkan 3 cabang: oranye (59 hari), hijau (107 hari), merah (55 hari).

**"Siku" dendrogram.** Kalau kita lihat ketinggian penggabungan terakhir:

```
... 7,891 → 9,159 → 16,528 → 23,727
                ↑        ↑
             lonjakan 1,805×  (terbesar)
```

Lonjakan 1,805× antara 9,159 dan 16,528 berarti: dua kelompok yang bergabung di ketinggian 16,528 memang sudah sangat berbeda. Berarti pemotongan paling wajar ada **tepat di bawah lonjakan itu**, yaitu menghasilkan **3 klaster**. Fungsi `analisis_gap()` menghitung ini otomatis dan hasilnya tersimpan di `analisis_gap_dendrogram.csv`.

### 3.6 Kenapa Perlu Transformasi Log dan Standardisasi

#### a) Transformasi log1p

Distribusi PM2.5 harian pada data ini:

```
min 15,06 | Q1 31,47 | median 40,67 | Q3 51,36 | max 132,97
```

Median 40,67 tetapi maksimum 132,97 — distribusi **menceng ke kanan** (right-skewed). Hanya sedikit hari yang sangat tercemar, tetapi nilainya 3× median.

Masalahnya, Euclidean distance memakai **selisih kuadrat**. Selisih 90 (antara 133 dan 43) menyumbang $90^2 = 8100$; selisih 20 hanya 400. Akibatnya:

- beberapa hari ekstrem mendominasi seluruh perhitungan jarak,
- semua hari "normal" tampak mirip satu sama lain,
- hasil clustering = "hari ekstrem vs sisanya" (persis fenomena yang muncul saat data mentah dipakai tanpa transformasi: k=2 menghasilkan ukuran `6 vs 220`).

Solusi: **log1p**, yaitu $\ln(1+x)$.

```python
log = np.log1p(mentah)
```

Kenapa `1 + x` dan bukan `ln(x)`? Karena `ln(0)` tidak terdefinisi. Dengan `1 + x`, nilai 0 tetap aman, dan untuk $x \gg 1$ hasilnya hampir sama dengan $\ln(x)$.

Efeknya: selisih 133 vs 43 menjadi $\ln(134) - \ln(44) = 4,90 - 3,78 = 1,12$, sedangkan 43 vs 33 menjadi $\ln(44)-\ln(34) = 3,78 - 3,53 = 0,25$. Rasio antar selisih tetap terjaga, tetapi skala ekstrem tidak lagi mendominasi.

#### b) Standardisasi z-score

Setelah log, satuannya masih berbeda:

| Fitur | Rentang | Satuan |
|---|---|---|
| pm25_mean | ±15 – 133 | µg/m³ |
| pm10_mean | ±29 – 242 | µg/m³ |
| co2_mean | ±412 – 457 | ppm |

Tanpa standardisasi, jarak didominasi oleh CO2 (angkanya ratusan) dan PM2.5 (puluhan) nyaris tidak berpengaruh. Padahal secara kesehatan, PM2.5 justru polutan paling penting.

**Z-score:**

$$z = \frac{x - \mu}{\sigma}$$

```python
Z = StandardScaler().fit_transform(log)
```

Hasilnya setiap kolom punya mean = 0 dan standar deviasi = 1 (populasi, `ddof=0`). Setelah ini, "1 satuan" pada PM2.5 dan "1 satuan" pada CO2 bermakna sama: **satu standar deviasi di atas rata-rata**.

> Di output Tahap 5 terlihat `std = 1,002`, bukan tepat 1,000. Itu karena `pandas.describe()` memakai standar deviasi sampel (`ddof=1`), sedangkan `StandardScaler` memakai populasi (`ddof=0`). Pengecekan di kode memakai `ddof=0` dan lolos dengan toleransi 1e-9 — jadi bukan bug.

### 3.7 Evaluasi Kualitas Klaster

#### a) Cophenetic Correlation Coefficient

Mengukur seberapa setia dendrogram merepresentasikan jarak asli:

$$c = \text{corr}\big(d_{ij}^{\text{asli}},\ d_{ij}^{\text{cophenetic}}\big)$$

$d_{ij}^{\text{cophenetic}}$ = ketinggian saat objek $i$ dan $j$ pertama kali berada di klaster yang sama. Nilai 1 = dendrogram sempurna, 0 = tidak ada hubungan.

```python
c, _ = cophenet(Z, jarak)   # jarak = pdist(X, metric="euclidean")
```

Interpretasi kasar: > 0,75 baik, 0,6–0,75 cukup, < 0,6 lemah.

**Catatan kritis:** metrik ini menilai **kualitas gambar dendrogram**, bukan kualitas klaster. Single linkage sering menang di sini justru karena chaining menghasilkan dendrogram yang "mulus". Karena itu ia dipakai sebagai pertimbangan, bukan penentu tunggal.

#### b) Silhouette Coefficient

Untuk setiap objek $i$:

$$s(i) = \frac{b(i) - a(i)}{\max\big(a(i), b(i)\big)}$$

- $a(i)$ = jarak rata-rata ke semua anggota **klaster sendiri**,
- $b(i)$ = jarak rata-rata ke semua anggota **klaster tetangga terdekat**.

Rentang −1 s/d 1:

| Nilai | Arti |
|---|---|
| ≈ 1 | objek jauh di dalam klasternya, sangat tepat |
| ≈ 0 | objek berada di perbatasan dua klaster |
| < 0 | objek **kemungkinan salah klaster** |

Skor akhir = rata-rata semua objek. Aturan praktis Kaufman & Rousseeuw: > 0,70 kuat, 0,51–0,70 wajar, 0,26–0,50 lemah-tapi-nyata, ≤ 0,25 tidak ada struktur substansial.

#### c) Davies-Bouldin Index

$$DB = \frac{1}{k}\sum_{i=1}^{k}\max_{j \neq i}\left(\frac{S_i + S_j}{M_{ij}}\right)$$

- $S_i$ = sebaran rata-rata anggota klaster $i$ terhadap centroid-nya,
- $M_{ij}$ = jarak antar centroid klaster $i$ dan $j$.

Semakin kecil semakin baik (minimum 0). Artinya: klaster rapat dan berjauhan satu sama lain.

#### d) Calinski-Harabasz Index (Variance Ratio Criterion)

$$CH = \frac{\text{tr}(B)/(k-1)}{\text{tr}(W)/(n-k)}$$

- $B$ = matriks sebaran **antar** klaster,
- $W$ = matriks sebaran **dalam** klaster,
- $n$ = jumlah objek, $k$ = jumlah klaster.

Semakin besar semakin baik. Kelebihan CH: nilainya tidak terbatas dan sudah memperhitungkan jumlah klaster, sehingga cocok untuk membandingkan k yang berbeda. Kekurangan: cenderung naik untuk klaster yang sangat rapat.

#### e) Aturan pemilihan k yang dipakai

Supaya tidak terkesan "pilih yang paling bagus di mata", aturannya dibuat eksplisit di fungsi `pilih_k()`:

1. **Kandidat = k ≥ 3.** k = 2 dikecualikan karena pada data ini hanya memisahkan sekelompok hari tercemar dari sisanya (55 vs 166) — secara substansi itu hanya "tercemar vs tidak", bukan segmentasi yang informatif.
2. **Pilih CH tertinggi** di antara kandidat. CH dipakai sebagai kriteria utama karena paling stabil dan sudah menghukum k yang berlebihan.
3. **Silhouette dan Davies-Bouldin sebagai pembanding** — kalau bertentangan jauh, perlu dicurigai.

Hasilnya k = 3, dan ini **didukung tiga bukti independen**:

| Bukti | Nilai pada k = 3 |
|---|---|
| Calinski-Harabasz | **186,05** (tertinggi di seluruh rentang k) |
| Siku dendrogram | lonjakan **1,805×** (terbesar) → k = 3 |
| Keseimbangan klaster | 55 / 59 / 107 (tidak ada singleton) |

Silhouette di k=3 (0,3506) memang lebih rendah dari k=2 (0,4066), tetapi selisihnya kecil dan k=2 tidak informatif. Perbedaan ini dibahas terbuka di [bagian 7](#7-validitas-keterbatasan-dan-pertanyaan-yang-mungkin-muncul).

### 3.8 PCA untuk Visualisasi

Principal Component Analysis memproyeksikan data berdimensi $p$ ke $q$ dimensi baru ($q < p$) yang **saling tidak berkorelasi** dan menangkap varians terbesar.

Langkahnya: standardisasi → matriks kovarians → eigen-decomposition → ambil eigenvector dengan eigenvalue terbesar.

Di sini PCA dipakai **hanya untuk visualisasi**, bukan untuk clustering. Alasannya:

- clustering tetap dilakukan pada 3 fitur asli supaya hasilnya bisa dijelaskan per variabel,
- PCA mempermudah mata manusia melihat pemisahan klaster di bidang 2D.

Hasil pada data ini: **PC1 = 72,9% varians, PC2 = 26,2%**, total **99,1%**. Artinya bidang 2D tersebut hampir merepresentasikan seluruh informasi — visualisasinya jujur, bukan menyesatkan.

### 3.9 Parameter Kualitas Udara

| Parameter | Sifat | Sumber utama | Kenapa penting |
|---|---|---|---|
| **PM2.5** | Partikel ≤ 2,5 µm | Pembakaran, asap, knalpot | Menembus alveolus, paling berbahaya bagi kesehatan |
| **PM10** | Partikel ≤ 10 µm | Debu jalan, konstruksi, tanah | Mengiritasi saluran napas atas |
| **CO2** | Gas | Respirasi, pembakaran, ventilasi buruk | Indikator sirkulasi udara, bukan polutan toksik |

**Panduan WHO 2021:** PM2.5 rata-rata 24 jam = **15 µg/m³**, tahunan = 5 µg/m³.

Pada data ini, **semua klaster melewati panduan 24 jam WHO** — bahkan klaster "Bersih" rata-ratanya 25,25 µg/m³ (1,7× panduan). Ini temuan penting yang perlu dinyatakan, bukan disembunyikan.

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
                    ────────────────────────────────────
   TAHAP 5  transformasi()           • log1p  (atasi skew)
                                     • z-score (samakan skala) → X (221 × 3)
                    ────────────────────────────────────
   TAHAP 6  evaluasi_linkage()       • 4 linkage × cophenetic → pilih Ward
                                     • Z = linkage(X, "ward")
                    ────────────────────────────────────
   TAHAP 7  evaluasi_k()             • silhouette, DB, CH untuk k = 2..8
            analisis_gap()           • siku dendrogram
                                     • → k = 3
                    ────────────────────────────────────
   TAHAP 8  bentuk_klaster()         • fcluster(maxclust, k=3)
                                     • penomoran ulang: 1 = PM2.5 terendah
                    ────────────────────────────────────
   TAHAP 9  evaluasi_final()         • sil 0,3506 | DB 0,9494 | CH 186,05
                                     • cophenetic 0,6375
                    ────────────────────────────────────
   TAHAP 10 plot_*(), simpan_hasil() • 13 gambar + 8 CSV
```

---

## 5. Penjelasan Tiap Tahap Kode

### 5.0 Dua utilitas yang dipakai di semua tahap

```python
def tahap(nomor, judul):
    print(f"\n{'=' * 78}")
    print(f"TAHAP {nomor}: {judul}")
    print("=" * 78)


def cek(kondisi, pesan):
    if kondisi:
        print(f"   [OK]    {pesan}")
    else:
        print(f"   [GAGAL] {pesan}")
        raise AssertionError(pesan)
```

`cek()` adalah **fail-fast assertion**. Kalau ada asumsi yang dilanggar (misalnya masih ada NaN di matriks fitur), program langsung berhenti dengan pesan jelas. Ini jauh lebih baik daripada melanjutkan dan menghasilkan klaster yang diam-diam salah.

Total ada **32 pengecekan** yang tersebar di seluruh pipeline. Contoh output:

```
   [OK]    Semua timestamp berhasil diparsing
   [OK]    Data terurut naik berdasarkan waktu
   [OK]    Sumbu waktu lengkap dan kontinu (6296 jam)
   [OK]    Rata-rata tiap kolom setelah z-score = 0
   [OK]    Rata-rata PM2.5 naik seiring nomor klaster (1 = paling bersih)
```

---

### Tahap 1 — `load_data()`

**Tujuan:** membaca CSV apa adanya, tanpa mengubah apa pun.

**Konsep:** *separation of concerns* — memuat data dan mengubah data adalah dua tanggung jawab berbeda. Tahap 1 hanya memastikan file terbaca dan kolom yang dibutuhkan ada.

```python
df = pd.read_csv(path)
cek(df.shape[0] > 0, "File berhasil dibaca dan tidak kosong")
cek("Datetime_start" in df.columns, "Kolom waktu 'Datetime_start' tersedia")
cek(all(k in df.columns for k in PETA_KOLOM),
    "Semua kolom variabel yang dibutuhkan tersedia")
```

**Hasil:**

```
Ukuran : 21756 baris x 13 kolom
Rentang: 2025-01-01 00:01:00 s/d 2025-09-20 07:43:00
```

---

### Tahap 2 — `bersihkan_dasar()`

**Tujuan:** membereskan masalah tingkat baris dan kolom.

**Tiga operasi:**

**(a) Parsing waktu.** Format aslinya `1/1/2025 0:01:00` (bulan/hari/tahun, bukan hari/bulan). Kalau format tidak dinyatakan eksplisit, pandas bisa salah tafsir (terutama untuk tanggal seperti 3/4/2025).

```python
df["datetime"] = pd.to_datetime(df["Datetime_start"], format="%m/%d/%Y %H:%M:%S")
```

**(b) Buang duplikat.** Ada 3 timestamp yang muncul lebih dari sekali. Duplikat dibuang dengan `keep="first"` karena tidak ada cara mengetahui mana yang "benar"; mengambil yang pertama adalah pilihan konservatif yang deterministik.

```python
df = df.drop_duplicates(subset="datetime", keep="first")
```

**(c) Buang kolom redundan.** Ini keputusan penting yang perlu alasan kuat:

| Kolom | Alasan dibuang |
|---|---|
| `Source`, `Device timezone` | konstan, varians 0, tidak bisa membedakan apa pun |
| `Datetime_end` | identik dengan `Datetime_start` (diverifikasi 100%) |
| `AQI US`, `AQI CN` | **turunan** dari PM2.5 → memasukkannya berarti memberi bobot ganda pada PM2.5 dan membuat klaster "bocor" |
| `Temperature (Fahrenheit)` | konversi linear Celsius, informasi 100% sama |
| `PM1 (ug/m3)` | korelasi > 0,99 dengan PM2.5 → multikolinearitas, mendistorsi jarak |

**Kenapa AQI dibuang?** AQI adalah **fungsi deterministik** dari konsentrasi polutan. Memasukkan AQI bersama PM2.5 berarti variabel yang sama dihitung dua kali (atau tiga kali, karena ada AQI US dan AQI CN). Dalam clustering, ini membuat dimensi "polusi" berbobot berlebihan relatif terhadap CO2 dan meteorologi. Prinsipnya: **fitur harus membawa informasi baru, bukan informasi yang sama dalam kemasan berbeda.**

**Hasil:** 21.753 baris, 5 kolom (`pm25`, `pm10`, `co2`, `temp`, `hum`), 0 NaN.

---

### Tahap 3 — `siapkan_data_per_jam()`

**Tujuan:** mengubah data 15 menit menjadi deret waktu per jam yang bersih.

#### (1) Deteksi saturasi sensor

```python
BATAS_SATURASI = {"pm25": 1798, "pm10": 2000, "pm1": 1798}
...
mask_saturasi = pd.Series(False, index=df.index)
for kolom, batas in BATAS_SATURASI.items():
    mask_saturasi |= df[kolom] >= batas
df.loc[mask_saturasi, kolom_terdampak] = np.nan
```

Kenapa `>=` dan bukan `==`? Karena kalau ada pembulatan, nilai bisa muncul sebagai 1797,9. Tanda `>=` lebih aman.

**Hasil:** 88 bacaan ditandai tidak valid.

#### (2) Resampling 15 menit → 1 jam

```python
per_jam = df.resample("h").mean()
```

`resample("h").mean()` mengelompokkan semua bacaan dalam satu jam lalu merata-ratakan. Bacaan pada 00:01, 00:16, 00:31, 00:46 masuk ke jam 00.

**Kenapa dirata-rata dan bukan diambil sampel?** Rata-rata memakai seluruh informasi dan menekan noise sensor. Mengambil satu bacaan (misalnya jam 00:00) berarti membuang 75% data.

**Kenapa 1 jam?** Karena pola harian kualitas udara punya siklus jam-jaman (jam sibuk pagi, percampuran atmosfer siang). Resolusi 15 menit terlalu detail dan berisik; resolusi harian menghapus pola tersebut.

**Hasil:** 6.296 slot jam (dari 1 Jan 00:00 sampai 20 Sep 07:00).

#### (3) Melengkapi sumbu waktu dan interpolasi

```python
grid = pd.date_range(per_jam.index.min().floor("h"),
                     per_jam.index.max().floor("h"), freq="h")
per_jam = per_jam.reindex(grid)

per_jam = per_jam.interpolate(method="time", limit=MAKS_JAM_INTERPOLASI,
                              limit_area="inside")
```

**Kenapa `reindex`?** Tanpa ini, jam yang tidak ada datanya akan **hilang** dari index, bukan muncul sebagai NaN. Kalau hilang, kita tidak bisa membedakan "jam 3 pagi tidak ada data" dari "jam 3 pagi tidak ada dalam rentang". `reindex` memaksa sumbu waktu utuh sehingga lubang terlihat.

**Kenapa `limit=2` dan `limit_area="inside"`?**

- `limit=2` → hanya mengisi celah maksimal 2 jam berturut-turut. Celah panjang (misalnya sensor mati 4 hari) **dibiarkan kosong** karena mengisi 96 jam dengan interpolasi berarti mengarang data.
- `limit_area="inside"` → tidak mengisi di ujung data (sebelum observasi pertama / sesudah terakhir), karena itu ekstrapolasi.

**Hasil:** 759 jam kosong → 728 setelah interpolasi (31 jam terisi). Sisanya 728 jam adalah lubang nyata.

#### (4) Pengecekan

```python
cek(len(per_jam) == len(grid), "Sumbu waktu lengkap dan kontinu")
cek(per_jam.index.to_series().diff().dropna().dt.total_seconds().eq(3600).all(),
    "Jarak antar baris tepat 1 jam")
cek(pm25_ada.ge(0).all(), "Tidak ada nilai PM2.5 negatif")
cek(pasangan["pm10"].ge(pasangan["pm25"]).all(),
    "Konsisten secara fisika: PM10 >= PM2.5")
```

Pengecekan PM10 ≥ PM2.5 adalah **validasi domain**: PM10 mencakup semua partikel ≤ 10 µm, termasuk PM2.5. Jadi secara fisika mustahil PM10 < PM2.5. Kalau muncul, itu tanda sensor rusak atau kolom tertukar.

> **Catatan bug yang ditemukan saat pengembangan:** versi awal memakai `(per_jam["pm25"] >= 0).all()`. Ini selalu `False` karena `NaN >= 0` bernilai `False`, sehingga pengecekan gagal padahal data benar. Perbaikannya: buang NaN dulu dengan `.dropna()` sebelum membandingkan. Ini contoh nyata kenapa setiap pengecekan harus diuji, bukan hanya ditulis.

---

### Tahap 4 — `buat_fitur_harian()`

**Tujuan:** mengubah 6.296 baris per jam menjadi **1 baris = 1 hari**.

**Konsep *feature engineering*:** clustering butuh satu vektor fitur per unit analisis. Unit yang dipilih adalah **hari** karena pertanyaan yang ingin dijawab adalah *"hari seperti apa saja yang terjadi di Benowo?"* — bukan *"jam seperti apa?"* (itu jawaban berbeda, dan bisa jadi analisis lanjutan).

```python
g = per_jam.groupby("tanggal")
harian = pd.DataFrame({
    "pm25_mean": g["pm25"].mean(),
    "pm25_max":  g["pm25"].max(),
    "pm25_std":  g["pm25"].std(),
    "pm10_mean": g["pm10"].mean(),
    "co2_mean":  g["co2"].mean(),
    "temp_mean": g["temp"].mean(),
    "hum_mean":  g["hum"].mean(),
    "n_jam":     g["pm25"].count(),     # kelengkapan
})
```

**Dua kelompok fitur:**

| Kelompok | Fitur | Dipakai untuk |
|---|---|---|
| **Fitur clustering** | `pm25_mean`, `pm10_mean`, `co2_mean` | menghitung jarak & membentuk klaster |
| **Fitur deskriptif** | `pm25_max`, `pm25_std`, `temp_mean`, `hum_mean` | hanya menjelaskan klaster setelah terbentuk |

**Kenapa dipisah?** Karena kalau `pm25_max` dan `pm25_std` ikut masuk, ketiganya akan sangat berkorelasi dengan `pm25_mean` (r > 0,94). Akibatnya dimensi "PM2.5" berbobot 3× lipat dibanding CO2, dan hasil clustering didominasi satu variabel. Dengan memakai **satu ringkasan per parameter**, tiap parameter diberi bobot setara.

Suhu dan kelembapan juga sengaja tidak dimasukkan ke clustering: keduanya **bukan polutan**, melainkan kondisi meteorologi. Perannya di sini adalah sebagai **variabel penjelas** — setelah klaster terbentuk, kita periksa apakah klaster tertentu cenderung terjadi pada suhu/kelembapan tertentu.

**Aturan kelengkapan:**

```python
harian_lengkap = harian[harian["n_jam"] == 24].drop(columns="n_jam")
```

Hanya hari dengan **24 jam lengkap** yang dipakai. Alasannya: vektor 3 dimensi butuh semua komponen. Hari dengan 20 jam akan punya rata-rata yang dihitung dari sampel berbeda — membandingkannya dengan hari 24 jam berarti membandingkan apel dengan jeruk.

Alternatif yang sengaja **tidak** dipilih: mengisi sisa jam dengan rata-rata harian. Itu akan "memaksa" hari bolong terlihat normal dan menyamarkan kualitas data yang buruk.

**Hasil:**

```
Hari dalam rentang data      : 263
Hari dengan 24 jam lengkap   : 221
Hari dibuang (data bolong)   : 42
```

42 hari hilang karena: 26 hari sensor mati total (termasuk 2–15 Maret dan 16–22 Juli), dan 16 hari sisanya hanya punya sebagian jam.

---

### Tahap 5 — `transformasi()`

**Tujuan:** menyiapkan matriks yang layak dihitung jaraknya.

```python
mentah = harian[fitur].copy()
log    = np.log1p(mentah)
Z      = StandardScaler().fit_transform(log)
```

**Urutan penting: log DULU, baru z-score.** Kalau dibalik, z-score akan dihitung pada data yang masih menceng, lalu log akan merusak sifat mean=0/std=1. Dengan urutan ini, z-score menormalkan data yang sudah lebih simetris.

**Statistik sebelum:**

```
        pm25_mean  pm10_mean  co2_mean
mean        42.89      80.15    430.00
std         17.28      29.24     10.49
min         15.06      28.93    411.95
median      40.67      76.62    428.32
max        132.97     241.67    456.85
```

**Setelah log1p + z-score:** mean = 0, std = 1 (populasi) untuk ketiga kolom.

**Pengecekan:**

```python
cek(np.isfinite(Z).all(), "Matriks hasil transformasi bebas NaN/inf")
cek(np.allclose(Z.mean(axis=0), 0, atol=1e-9), "Rata-rata tiap kolom = 0")
cek(np.allclose(Z.std(axis=0, ddof=0), 1, atol=1e-9), "Std tiap kolom = 1")
```

Pengecekan `isfinite` krusial: kalau ada `inf` atau `NaN` yang lolos, `linkage()` akan menghasilkan dendrogram sampah tanpa error yang jelas.

---

### Tahap 6 — `evaluasi_linkage()`

**Tujuan:** memilih metode linkage berdasarkan bukti, bukan kebiasaan.

```python
for m in ("ward", "complete", "average", "single"):
    Z = linkage(X, method=m, metric="euclidean")
    c, _ = cophenet(Z, jarak)
    ukuran = np.bincount(fcluster(Z, t=3, criterion="maxclust"))[1:]
```

Kolom `ukuran_klaster_jika_k3` sengaja ditambahkan karena cophenetic correlation saja menyesatkan:

| Linkage | Cophenetic | Ukuran klaster (k=3) | Diagnosis |
|---|---|---|---|
| average | 0,6761 | 1 – 50 – 170 | ada singleton → tidak berguna |
| **ward** | **0,6375** | **55 – 59 – 107** | **seimbang** |
| single | 0,5126 | 1 – 1 – 219 | chaining parah |
| complete | 0,4711 | 11 – 105 – 105 | cukup, tapi dendrogram kurang setia |

**Kesimpulan:** average menang di cophenetic tetapi kalah secara struktur. Ward dipilih karena menghasilkan tiga klaster yang semuanya berisi puluhan hari — bisa diinterpretasi dan bisa dipakai.

Ini pelajaran metodologis yang penting: **jangan memilih metode dari satu angka saja**. Angka itu harus dibaca bersama bentuk hasilnya.

---

### Tahap 7 — `evaluasi_k()` dan `analisis_gap()`

**Tujuan:** menentukan jumlah klaster.

```python
for k in range(2, 9):
    label = fcluster(Z, t=k, criterion="maxclust")
    baris.append({
        "k": k,
        "ukuran_min": int(np.bincount(label)[1:].min()),
        "silhouette": silhouette_score(X, label),
        "davies_bouldin": davies_bouldin_score(X, label),
        "calinski_harabasz": calinski_harabasz_score(X, label),
    })
```

**Hasil lengkap:**

| k | ukuran min | ukuran max | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---|---|---|---|---|
| 2 | 55 | 166 | **0,4066** | **0,8895** | 161,59 |
| **3** | **55** | **107** | 0,3506 | 0,9494 | **186,05** |
| 4 | 46 | 61 | 0,3171 | 0,9471 | 163,92 |
| 5 | 22 | 61 | 0,3140 | 1,0610 | 154,33 |
| 6 | 22 | 61 | 0,3091 | 1,1048 | 151,56 |
| 7 | 10 | 61 | 0,3219 | 0,9289 | 156,46 |
| 8 | 10 | 46 | 0,2894 | 0,9218 | 153,70 |

**Cara membacanya:**

- Silhouette dan DB "menang" di k=2, tetapi k=2 hanya memisahkan 55 hari tercemar dari 166 hari sisanya. Secara substansi itu bukan segmentasi, melainkan ambang batas.
- CH mencapai puncak jelas di k=3 (186,05), lalu turun tajam di k=4 (163,92). Puncak yang tajam dan tunggal adalah sinyal kuat.
- Di k=3, semua klaster berisi ≥ 55 hari. Di k=5 ke atas, muncul klaster berisi 22 hari ke bawah yang mulai sulit diinterpretasi.

**Analisis siku dendrogram** (`analisis_gap`) memberi bukti ketiga:

```
k_jika_dipotong_di_sini  tinggi_bawah  tinggi_atas  rasio_lonjakan
                      3         9.159        16.528           1.805   ← terbesar
                      2        16.528        23.727           1.436
                      7         5.199         6.848           1.317
```

Lonjakan 1,805× terjadi tepat sebelum terbentuk 3 klaster. Artinya dendrogram sendiri "mengatakan" bahwa pemotongan paling alami menghasilkan 3 kelompok.

**Keputusan:** k = 3, didukung CH (tertinggi), siku dendrogram (terbesar), dan keseimbangan ukuran klaster.

---

### Tahap 8 — `bentuk_klaster()`

**Tujuan:** membentuk klaster final dan memberi nomor yang bermakna.

```python
label = fcluster(Z, t=k, criterion="maxclust")
```

`fcluster(..., criterion="maxclust")` memotong dendrogram sehingga terbentuk **paling banyak** `k` klaster.

**Masalah:** label dari `fcluster` bersifat **arbitrer**. Klaster "1" bisa berarti apa saja, dan bisa berubah kalau data diurutkan berbeda. Kalau dibiarkan, hasil tidak bisa dibandingkan antar-run dan tidak bisa dijelaskan.

**Solusi: penomoran ulang berdasarkan rata-rata PM2.5.**

```python
urutan = np.argsort([X[label == c, 0].mean() for c in range(1, k + 1)]) + 1
peta = {lama: baru for baru, lama in enumerate(urutan, start=1)}
label_baru = np.array([peta[l] for l in label])
```

Kolom ke-0 dari `X` adalah `pm25_mean` (urutan `FITUR_KLASTER`). Setelah ini:

- **Klaster 1** = rata-rata PM2.5 terendah → "Bersih"
- **Klaster 2** = menengah → "Sedang"
- **Klaster 3** = tertinggi → "Tercemar"

**Pengecekan:**

```python
cek(np.all(np.diff([X[label_baru == c, 0].mean() for c in range(1, k+1)]) > 0),
    "Rata-rata PM2.5 naik seiring nomor klaster (1 = paling bersih)")
```

Pengecekan ini memastikan urutannya benar-benar monoton, bukan hanya "kebetulan terurut".

**Hasil:** 59 / 107 / 55 hari.

---

### Tahap 9 — `evaluasi_final()`

**Tujuan:** mengukur kualitas model final dan memastikan hasilnya masuk akal.

```python
sil = silhouette_score(X, label)
db  = davies_bouldin_score(X, label)
ch  = calinski_harabasz_score(X, label)
coph, _ = cophenet(Z, pdist(X, metric="euclidean"))
```

**Hasil:**

| Metrik | Nilai | Interpretasi |
|---|---|---|
| Silhouette | **0,3506** | struktur **lemah tapi nyata** (0,26–0,50) |
| Davies-Bouldin | **0,9494** | < 1 → klaster cukup rapat dan terpisah |
| Calinski-Harabasz | **186,05** | tinggi untuk 221 objek |
| Cophenetic correlation | **0,6375** | dendrogram cukup setia |

**Silhouette per klaster** (dari `06_silhouette.png`):

| Klaster | Rata-rata silhouette |
|---|---|
| 1 (Bersih) | 0,372 |
| 2 (Sedang) | 0,361 |
| 3 (Tercemar) | 0,308 |

Klaster 3 punya nilai terendah — wajar, karena hari-hari tercemar punya variasi besar (dari 55 sampai 133 µg/m³) sehingga batasnya lebih kabur. Ada **15 hari dengan silhouette negatif** (minimum −0,30), artinya hari-hari itu berada lebih dekat ke klaster lain. Ini normal pada data lingkungan yang bersifat kontinu dan **tidak dihapus**, karena menghapusnya akan membuat evaluasi terlihat lebih bagus dari kenyataan.

**Pengecekan:**

```python
cek(sil > 0, "Silhouette positif: objek lebih dekat ke klasternya sendiri")
cek(db > 0, "Davies-Bouldin bernilai positif")
cek(ch > 0, "Calinski-Harabasz bernilai positif")
cek(len(np.unique(label)) >= 2, "Model final punya minimal 2 klaster")
```

---

### Tahap 10 — Visualisasi dan Penyimpanan

Tiga belas gambar, masing-masing dengan fungsi berbeda:

| File | Isi | Untuk apa |
|---|---|---|
| `01_distribusi_fitur.png` | histogram 3 fitur | membuktikan data menceng → alasan log1p |
| `02_pola_waktu.png` | PM2.5 per jam & per bulan | EDA, melihat pola musiman |
| `03_dendrogram.png` | dendrogram penuh + ringkas | bukti visual k=3 |
| `04_evaluasi_linkage.png` | bar cophenetic | perbandingan linkage |
| `05_evaluasi_k.png` | kurva sil/DB/CH | dasar pemilihan k |
| `06_silhouette.png` | silhouette per hari | kualitas per objek |
| `07_pca_klaster.png` | scatter PCA 2D | pemisahan klaster |
| `08_profil_klaster.png` | pola harian + centroid z | karakter tiap klaster |
| `09_heatmap_klaster.png` | heatmap z-score per hari | melihat pola menyeluruh |
| `10_boxplot_klaster.png` | boxplot per variabel | sebaran & outlier |
| `11_timeline_klaster.png` | klaster per tanggal + per bulan | dinamika waktu |
| `12_scatter_sebaran.png` | scatter 3 pasangan fitur, 2 baris | **sebaran data** per klaster & per bulan |
| `13_scatter_3d.png` | scatter 3D tiga sudut | bentuk awan data secara utuh |

**Beberapa catatan implementasi:**

**Dendrogram dua panel.** Dengan 221 daun, dendrogram penuh tidak terbaca. Panel atas menampilkan struktur penuh tanpa label (untuk melihat bentuk), panel bawah memakai `truncate_mode="lastp", p=30` yang meringkas 30 penggabungan terakhir dengan label jumlah anggota.

**Heatmap dengan garis pemisah klaster.**

```python
batas = np.cumsum(np.bincount(label)[1:])[:-1]
for b in batas:
    ax.axhline(b, color="black", lw=1.5)
```

`np.bincount(label)[1:]` = ukuran tiap klaster; `cumsum` = posisi kumulatif; garis ditarik di batas antar klaster.

**PCA.**

```python
pca = PCA(n_components=2, random_state=42)
P = pca.fit_transform(X)
ev = pca.explained_variance_ratio_ * 100
```

Label sumbu menyertakan persentase varians supaya pembaca tahu seberapa banyak informasi yang ditampilkan (di sini 99,1% — sangat representatif).

**Scatter sebaran.** `plot_scatter_sebaran()` menyusun grid 2×3: tiga pasangan fitur (PM2.5–PM10, PM2.5–CO2, PM10–CO2) × dua pewarnaan (klaster dan bulan). Centroid ditandai `marker="X"` dengan `zorder=5` agar selalu di atas titik lain. `plot_scatter_3d()` menambahkan tampilan tiga dimensi dari tiga azimut berbeda, karena satu sudut pandang 3D selalu menyembunyikan sebagian data di belakang.

> Semua scatter memakai **satuan asli**, bukan z-score. Alasannya: tujuannya agar pembaca bisa langsung membaca "hari dengan PM2.5 60 µg/m³". Kalau memakai z-score, angkanya kehilangan makna fisik.

---

## 6. Hasil dan Interpretasi

### 6.1 Profil tiap klaster

| | Klaster 1 — **Bersih** | Klaster 2 — **Sedang** | Klaster 3 — **Tercemar** |
|---|---|---|---|
| Jumlah hari | 59 (26,7%) | 107 (48,4%) | 55 (24,9%) |
| PM2.5 rata-rata | **25,25** µg/m³ | **41,95** µg/m³ | **63,63** µg/m³ |
| PM2.5 maksimum (rata-rata harian) | 53,68 | 88,38 | 156,90 |
| PM10 rata-rata | 49,44 | 78,85 | 115,62 |
| CO2 rata-rata | 426,34 ppm | 426,03 ppm | **441,63 ppm** |
| Suhu rata-rata | 28,71 °C | 29,23 °C | 29,06 °C |
| Kelembapan rata-rata | 81,65% | 77,48% | 81,49% |
| Jam puncak PM2.5 | 07.00 | 07.00 | 06.00 |

**Pembacaan:**

- Rasio PM2.5 klaster 3 terhadap klaster 1 adalah **2,5×** (63,63 vs 25,25). Ini pemisahan yang nyata, bukan sekadar perbedaan tipis.
- PM10 dan PM2.5 bergerak bersama (rasio PM2.5/PM10 ≈ 0,51–0,55 di semua klaster). Artinya sumbernya sama: partikel halus mendominasi, bukan debu kasar. Kalau PM10 naik jauh lebih cepat dari PM2.5, itu akan menandakan sumber debu (jalan/konstruksi).
- CO2 hanya berbeda di klaster 3 (441,63 vs ±426). CO2 yang lebih tinggi **bersamaan** dengan PM2.5 tinggi menunjukkan udara yang terperangkap — ventilasi buruk, bukan sekadar emisi lebih banyak.

### 6.2 Pola harian (diurnal)

Dari `08_profil_klaster.png`, ketiga klaster punya bentuk kurva yang **mirip tetapi berbeda ketinggian**:

```
Puncak  : 06.00–07.00
Lembah  : 12.00–13.00
Naik lagi: 17.00–23.00
```

Bentuk ini khas kualitas udara perkotaan:

- **pagi (06–07):** jam sibuk + lapisan inversi masih tipis, polutan terperangkap di permukaan,
- **siang (12–13):** matahari memanaskan permukaan, lapisan pencampuran (*mixing layer*) naik, polutan terdilusi → konsentrasi turun,
- **sore–malam:** aktivitas kembali meningkat sementara pencampuran melemah.

Yang penting: **bentuknya sama, levelnya berbeda**. Ini menunjukkan bahwa perbedaan antar klaster bukan soal "jenis hari yang berbeda secara kualitatif", melainkan **intensitas** yang berbeda. Klaster 3 adalah "versi diperparah" dari pola yang sama.

Implikasi praktis: kalau ingin menurunkan paparan, intervensi paling efektif adalah pada **pagi hari 06–08**, karena di situlah semua klaster mencapai puncaknya.

### 6.3 Pola musiman

Komposisi klaster per bulan (dari `11_timeline_klaster.png`):

| Bulan | Bersih | Sedang | Tercemar | Total |
|---|---|---|---|---|
| Jan | 16 | 8 | 3 | 27 |
| Feb | 11 | 14 | 3 | 28 |
| Mar | 6 | 7 | 2 | 15 |
| Apr | 3 | 14 | **13** | 30 |
| Mei | 7 | 11 | **13** | 31 |
| Jun | 4 | 10 | **16** | 30 |
| Jul | 1 | 7 | 3 | 11 |
| Agu | 4 | 24 | 2 | 30 |
| Sep | 7 | 12 | 0 | 19 |

**Temuan:**

- **76% hari tercemar (42 dari 55) terjadi pada April–Juni.** Ini paruh akhir musim hujan menuju musim kemarau.
- **Hari bersih terkonsentrasi Januari–Maret** (33 dari 59) — puncak musim hujan, hujan mencuci partikel dari udara (*wet deposition*).
- Juli secara agregat punya PM2.5 tertinggi (82 µg/m³), tetapi hanya 11 hari yang lolos filter kelengkapan — sebagian besar Juli tidak punya data 24 jam. **Ini keterbatasan yang harus disebutkan**, bukan diabaikan.
- September hanya 19 hari dan **tidak ada** hari tercemar. Namun sampelnya kecil, jadi tidak boleh disimpulkan sebagai perbaikan permanen.

**Mekanisme yang masuk akal:** curah hujan menurunkan PM2.5 melalui *wet deposition* (partikel terikat tetesan air lalu jatuh). Sebaliknya, musim kemarau meningkatkan PM2.5 melalui debu kering, tidak ada pencucian atmosfer, dan (di Benowo) potensi kebakaran/aktivitas TPA.

> Penting: hubungan ini **korelasional**, bukan kausal. Skrip ini tidak melakukan uji kausalitas. Untuk klaim kausal diperlukan data curah hujan, arah angin, dan analisis statistik tersendiri.

### 6.4 Pemisahan visual (PCA)

`07_pca_klaster.png`: PC1 (72,9%) memisahkan klaster 1 (kiri, PM rendah) dari klaster 3 (kanan, PM tinggi), dengan klaster 2 di tengah. Ada sedikit tumpang tindih di perbatasan — konsisten dengan silhouette 0,35 yang berarti "terpisah tetapi tidak sempurna".

Kalau klaster benar-benar terpisah sempurna, akan ada celah kosong yang jelas antar kelompok. Di sini tidak ada, karena kualitas udara adalah **kontinuum**, bukan kategori alami. Klaster yang terbentuk adalah hasil pemotongan kontinuum itu pada titik yang paling wajar.

### 6.5 Sebaran data (scatter plot)

`12_scatter_sebaran.png` menampilkan **setiap hari sebagai satu titik** pada tiga pasangan fitur. Baris atas diwarnai menurut klaster, baris bawah diwarnai menurut bulan. Tanda **X** besar adalah centroid tiap klaster.

**Apa yang terlihat:**

1. **PM2.5 vs PM10 — membentuk pita diagonal yang sangat rapat.**
   Korelasi keduanya 0,973. Artinya kedua ukuran ini menangkap sumber partikel yang **sama**; PM10 hanya menambahkan sedikit informasi tentang partikel kasar. Ketiga klaster terpotong rapi di sepanjang pita itu: klaster 1 di ujung kiri bawah (PM2.5 ±25), klaster 3 di kanan atas (PM2.5 ±64). Ini pemisahan paling jelas dari ketiga panel.

2. **PM2.5 vs CO2 — tidak membentuk garis, membentuk awan.**
   Korelasi hanya 0,376. Titik-titik menyebar ke arah vertikal (CO2) tanpa pola rapi terhadap PM2.5. Inilah alasan CO2 tetap dipakai: ia membawa informasi yang **tidak dimiliki** PM2.5. Kalau CO2 sangat berkorelasi dengan PM2.5, variabel ini hanya akan menambah bobot tanpa menambah pengetahuan.

3. **Klaster 3 menempati CO2 yang lebih tinggi.**
   Centroid klaster 3 berada di CO2 ±441, sementara klaster 1 dan 2 di ±426. Kombinasi "PM tinggi **dan** CO2 tinggi" menunjukkan udara yang terperangkap — polutan diproduksi lalu tidak terbawa keluar.

4. **Ada tumpang tindih antar klaster, terutama di sumbu CO2.**
   Beberapa hari klaster 1 punya CO2 lebih tinggi daripada hari klaster 3. Ini konsisten dengan silhouette 0,35: pemisahan nyata tetapi tidak sempurna. Kalau semua titik terpisah bersih, silhouette akan mendekati 0,7.

5. **Baris bawah (per bulan) memperlihatkan pergeseran musiman.**
   Titik bulan **April, Mei, Juni** (hijau-kuning) berkumpul di kanan atas pita diagonal, sedangkan **Januari–Maret** (ungu-biru) di kiri bawah. Ini adalah bukti visual dari temuan di [6.3](#63-pola-musiman) — dan penting dicatat: **bulan tidak dipakai sebagai fitur clustering**. Pergeseran ini murni akibat nilai PM2.5/PM10/CO2, sehingga kesesuaiannya merupakan validasi independen.

6. **`13_scatter_3d.png` memperlihatkan bentuk awan data secara utuh.**
   Dari tiga sudut, data membentuk **lempeng diagonal yang tipis** (karena PM2.5 dan PM10 hampir segaris) dengan sebaran tambahan pada sumbu CO2. Tidak ada gugus bola yang terpisah — sekali lagi menegaskan bahwa struktur data ini adalah kontinuum, bukan kelompok diskret.

**Cara membaca yang salah:** melihat scatter lalu menyimpulkan "titik-titik ini mengelompok sendiri". Yang benar: warna klaster **dihasilkan oleh algoritma**, bukan sebaliknya. Scatter dipakai untuk **memeriksa** apakah klaster yang dihasilkan masuk akal, bukan untuk membentuknya.

---

## 7. Validitas, Keterbatasan, dan Pertanyaan yang Mungkin Muncul

### 7.1 Apakah silhouette 0,35 itu "jelek"?

Tidak jelek, tetapi juga tidak kuat. Menurut Kaufman & Rousseeuw, 0,26–0,50 berarti **"struktur lemah, tetapi bisa jadi nyata"**. Beberapa pertimbangan:

1. **Data lingkungan memang kontinu.** Tidak ada batas alami yang tajam antara "hari sedang" dan "hari tercemar". Silhouette tinggi (0,7+) biasanya muncul pada data yang memang punya kelompok diskret (misalnya data pelanggan dengan segmen jelas).
2. **221 objek di ruang 3 dimensi** relatif tersebar. Semakin banyak objek dan semakin sedikit dimensi, semakin sulit mendapat silhouette tinggi.
3. **Angka ini jujur.** Nilai bisa dinaikkan dengan mudah — misalnya memakai k=2 (0,4066) atau hanya memakai PM2.5 (bisa > 0,5) — tetapi itu berarti mengorbankan kedalaman analisis demi angka.

Yang lebih penting: klaster yang dihasilkan **konsisten secara eksternal**. Klaster 3 terkonsentrasi di April–Juni, klaster 1 di Januari–Maret. Pola musiman ini **tidak dipakai** saat clustering (fitur hanya PM2.5, PM10, CO2), jadi kesesuaiannya merupakan **validasi independen** bahwa klaster yang terbentuk bermakna.

### 7.2 Kenapa tidak pakai K-Means?

Bukan karena K-Means salah, tetapi karena tujuannya berbeda:

| | Hierarchical | K-Means |
|---|---|---|
| Jumlah klaster | ditentukan setelah melihat dendrogram | harus ditentukan di awal |
| Bentuk klaster | bebas (tidak harus bulat) | cenderung bulat |
| Hasil | deterministik | tergantung inisialisasi |
| Visualisasi | dendrogram (kaya informasi) | tidak ada |
| Skala data | O(n²) memori | O(n) |

Untuk **eksplorasi** dan dataset kecil-menengah (221 objek), hierarchical lebih informatif karena seluruh riwayat penggabungan bisa diperiksa.

### 7.3 Apakah memakai 3 fitur saja tidak terlalu sedikit?

Justru sebaliknya: 3 fitur dipilih karena **setiap fitur mewakili satu parameter yang berbeda**. Menambahkan fitur yang sangat berkorelasi (PM1, AQI, pm25_max, pm25_std) tidak menambah informasi, hanya menambah bobot pada dimensi yang sama.

Kalau ingin analisis lebih kaya, arah yang lebih baik adalah:
- menambah **variabel eksternal** (curah hujan, kecepatan angin, hari libur),
- atau mengubah **unit analisis** (misalnya jam × hari, lalu cluster pola).

### 7.4 Apakah penghapusan 42 hari merusak hasil?

42 hari dibuang karena datanya **tidak lengkap**, bukan karena nilainya ekstrem. Membiarkannya masuk akan menciptakan bias yang lebih besar: rata-rata harian yang dihitung dari 10 jam pagi saja akan tampak berbeda sistematis dari rata-rata 24 jam.

Yang perlu dicatat: pembuangan ini **tidak acak** — Juli kehilangan banyak hari (sensor mati 2–4, 16–22 Juli). Jadi kesimpulan tentang Juli harus hati-hati.

### 7.5 Kenapa hari ekstrem tidak dijadikan klaster sendiri?

Karena nilai ekstrem di data ini sebagian besar adalah **saturasi sensor** (1798/2000), bukan pengukuran sebenarnya. Setelah saturasi ditandai sebagai *missing*, hari-hari dengan PM2.5 sangat tinggi (misalnya 133 µg/m³) tetap masuk ke klaster 3 — dan itu benar, karena nilai itu masih dalam jangkauan alat.

Kalau saturasi tidak ditangani, hasilnya akan seperti ini (dari eksperimen pada data mentah): k=2 menghasilkan ukuran **6 vs 220** dengan silhouette 0,94. Angka silhouette-nya terlihat luar biasa, tetapi klaster "6 hari" itu sebenarnya **artefak alat**, bukan fenomena udara. Ini contoh bahwa metrik tinggi bisa menyesatkan.

### 7.6 Apakah hasil ini bisa digeneralisasi?

Terbatas, karena:

- **satu lokasi** (Benowo), satu perangkat,
- **9 bulan** (Jan–Sep 2025), tidak mencakup siklus tahunan penuh,
- sensor *low-cost* (AirVisual Pro) punya akurasi lebih rendah dari stasiun referensi,
- CO2 dari sensor ini bisa terpengaruh ventilasi lokal, bukan CO2 atmosferik.

Untuk generalisasi diperlukan data multi-lokasi dan multi-tahun.

---

## 8. Cara Menjalankan

### 8.1 Instalasi

```bash
pip install -r requirements.txt
```

Isi `requirements.txt`:

```
pandas
numpy
scipy
scikit-learn
matplotlib
seaborn
```

### 8.2 Menjalankan

```bash
# default: cari CSV otomatis, output ke ./hasil_hierarchical_benowo
python3 hierarchical_benowo.py

# tentukan file dan folder output
python3 hierarchical_benowo.py --input AirQuality_Benowo_xv6vmsv.csv \
                               --output hasil_hierarchical_benowo

# paksa jumlah klaster
python3 hierarchical_benowo.py --k 4

# ganti metode linkage (untuk perbandingan)
python3 hierarchical_benowo.py --linkage complete

# tampilkan gambar di layar (butuh GUI)
python3 hierarchical_benowo.py --show
```

### 8.3 Argumen

| Argumen | Default | Keterangan |
|---|---|---|
| `--input`, `-i` | cari otomatis | path file CSV |
| `--output`, `-o` | `hasil_hierarchical_benowo` | folder output |
| `--k` | otomatis | jumlah klaster |
| `--linkage` | `ward` | `ward` / `complete` / `average` / `single` |
| `--show` | mati | tampilkan gambar |

### 8.4 Di Google Colab

```python
from google.colab import files
uploaded = files.upload()          # pilih CSV
!python3 hierarchical_benowo.py --input AirQuality_Benowo_xv6vmsv.csv
```

Backend matplotlib sudah diset `Agg` sehingga aman di lingkungan tanpa tampilan.

---

## 9. Daftar Output

Semua tersimpan di folder `hasil_hierarchical_benowo/`.

### 9.1 Tabel (CSV)

| File | Isi |
|---|---|
| `fitur_harian_asli.csv` | matriks 221 × 3 dalam satuan asli |
| `fitur_harian_terstandar.csv` | matriks setelah log1p + z-score |
| `evaluasi_linkage.csv` | cophenetic + ukuran klaster per linkage |
| `evaluasi_k.csv` | silhouette, DB, CH untuk k = 2..8 |
| `analisis_gap_dendrogram.csv` | lonjakan tinggi penggabungan (siku dendrogram) |
| `metrik_akhir.csv` | 4 metrik evaluasi final |
| `ringkasan_klaster.csv` | profil tiap klaster |
| `hasil_klaster.csv` | data harian + label klaster + nama klaster |

### 9.2 Gambar (PNG)

| File | Isi |
|---|---|
| `01_distribusi_fitur.png` | histogram fitur (bukti skew) |
| `02_pola_waktu.png` | pola per jam dan per bulan |
| `03_dendrogram.png` | dendrogram penuh + ringkas, garis potong |
| `04_evaluasi_linkage.png` | perbandingan cophenetic |
| `05_evaluasi_k.png` | kurva silhouette / DB / CH |
| `06_silhouette.png` | silhouette per hari |
| `07_pca_klaster.png` | proyeksi PCA 2D |
| `08_profil_klaster.png` | pola harian + centroid z-score |
| `09_heatmap_klaster.png` | heatmap fitur per hari |
| `10_boxplot_klaster.png` | boxplot tiap variabel per klaster |
| `11_timeline_klaster.png` | klaster per tanggal + komposisi bulanan |
| `12_scatter_sebaran.png` | scatter 2D tiga pasangan fitur (per klaster & per bulan) |
| `13_scatter_3d.png` | scatter 3D dari tiga sudut pandang |

---

## Lampiran: Ringkasan Rumus

| Konsep | Rumus |
|---|---|
| Jarak Euclidean | $d=\sqrt{\sum_i (x_i-y_i)^2}$ |
| Ward | $\Delta = \frac{n_A n_B}{n_A+n_B}\lVert \bar{x}_A-\bar{x}_B\rVert^2$ |
| Single | $\min d(a,b)$ |
| Complete | $\max d(a,b)$ |
| Average | $\frac{1}{\lvert A\rvert\lvert B\rvert}\sum\sum d(a,b)$ |
| Log1p | $x' = \ln(1+x)$ |
| Z-score | $z=\frac{x-\mu}{\sigma}$ |
| Silhouette | $s=\frac{b-a}{\max(a,b)}$ |
| Davies-Bouldin | $DB=\frac{1}{k}\sum_i \max_{j\neq i}\frac{S_i+S_j}{M_{ij}}$ |
| Calinski-Harabasz | $CH=\frac{\text{tr}(B)/(k-1)}{\text{tr}(W)/(n-k)}$ |
| Cophenetic | $c=\text{corr}(d_{\text{asli}}, d_{\text{cophenetic}})$ |

---

*Dokumen ini dibuat berdasarkan eksekusi nyata `hierarchical_benowo.py` pada `AirQuality_Benowo_xv6vmsv.csv`. Semua angka di dalamnya berasal dari output program, bukan perkiraan.*
