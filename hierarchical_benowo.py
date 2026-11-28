#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
HIERARCHICAL CLUSTERING (AGGLOMERATIVE) KUALITAS UDARA HARIAN
Lokasi  : Benowo, Surabaya  (sensor AirVisual Pro, ID: xv6vmsv)
Dataset : AirQuality_Benowo_xv6vmsv.csv  (resolusi 15 menit, 01/01/2025 - 20/09/2025)
Tujuan  : Mengelompokkan HARI berdasarkan tingkat pencemaran udara
          (PM2.5, PM10, CO2) menggunakan hierarchical clustering.
================================================================================

ALUR PIPELINE (10 tahap, tiap tahap punya fungsi sendiri + pengecekan):
   1. Load data mentah                 -> load_data()
   2. Cleaning dasar                   -> bersihkan_dasar()
   3. Deteksi & tangani nilai tidak valid (saturasi sensor, gap waktu)
                                       -> siapkan_data_per_jam()
   4. Agregasi harian (feature engineering)
                                       -> buat_fitur_harian()
   5. Transformasi log + standardisasi -> transformasi()
   6. Pemilihan metode linkage         -> evaluasi_linkage()
   7. Pemilihan jumlah klaster (k)     -> evaluasi_k()
   8. Pembentukan model final          -> bentuk_klaster()
   9. Evaluasi kualitas klaster        -> evaluasi_final()
  10. Visualisasi & penyimpanan hasil  -> plot_*()

Cara pakai:
    python3 hierarchical_benowo.py
    python3 hierarchical_benowo.py --input AirQuality_Benowo_xv6vmsv.csv \
                                   --output hasil_hierarchical_benowo --k 3
    python3 hierarchical_benowo.py --show          # tampilkan plot (butuh GUI)

Dependensi (requirements.txt):
    pandas, numpy, scipy, scikit-learn, matplotlib, seaborn
================================================================================
"""

import argparse
import glob
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")  # backend non-GUI: aman untuk server / Colab / Kaggle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titleweight"] = "bold"

# ----------------------------------------------------------------------------
# KONFIGURASI GLOBAL
# ----------------------------------------------------------------------------
NAMA_FILE_DEFAULT = "AirQuality_Benowo_xv6vmsv.csv"

# Kolom mentah -> nama pendek
PETA_KOLOM = {
    "PM2.5 (ug/m3)": "pm25",
    "PM10 (ug/m3)": "pm10",
    "PM1 (ug/m3)": "pm1",
    "CO2 (ppm)": "co2",
    "Temperature (Celsius)": "temp",
    "Humidity (%)": "hum",
}

# Batas atas jangkauan sensor. Nilai yang menempel di batas ini adalah
# SATURASI (sensor "mentok"), bukan pengukuran sebenarnya.
BATAS_SATURASI = {"pm25": 1798, "pm10": 2000, "pm1": 1798}

# Fitur yang dipakai untuk clustering (satu ringkasan per parameter pencemar)
FITUR_KLASTER = ["pm25_mean", "pm10_mean", "co2_mean"]

# Fitur pendukung (TIDAK dipakai clustering, hanya untuk interpretasi)
FITUR_DESKRIPTIF = ["pm25_max", "pm25_std", "temp_mean", "hum_mean"]

# Ambang interpolasi: hanya celah pendek (<= 2 jam) yang diisi.
# Celah panjang dibiarkan kosong supaya hari tersebut dibuang, bukan direkayasa.
MAKS_JAM_INTERPOLASI = 2

# Rentang k yang dievaluasi
K_MIN, K_MAX = 2, 8

# Nama klaster untuk k=3 (diurutkan dari PM2.5 terendah ke tertinggi)
NAMA_KLASTER_3 = {1: "Bersih", 2: "Sedang", 3: "Tercemar"}

METODE_LINKAGE = ("ward", "complete", "average", "single")

BULAN_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
    7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}


# ----------------------------------------------------------------------------
# UTILITAS: header tahap + pengecekan
# ----------------------------------------------------------------------------
def tahap(nomor, judul):
    """Cetak header tahap agar log mudah dibaca."""
    print(f"\n{'=' * 78}")
    print(f"TAHAP {nomor}: {judul}")
    print("=" * 78)


def cek(kondisi, pesan):
    """
    Pengecekan otomatis setiap tahap.
    Jika kondisi salah -> proses dihentikan (fail fast) supaya tidak
    menghasilkan klaster yang diam-diam salah.
    """
    if kondisi:
        print(f"   [OK]    {pesan}")
    else:
        print(f"   [GAGAL] {pesan}")
        raise AssertionError(pesan)


def cari_file_input(path_input):
    """Tentukan file CSV: pakai --input, kalau tidak ada cari otomatis."""
    if path_input and os.path.isfile(path_input):
        return path_input
    for pola in (NAMA_FILE_DEFAULT, "AirQuality_Benowo*.csv", "*.csv"):
        kandidat = sorted(glob.glob(pola))
        if kandidat:
            return kandidat[0]
    sys.exit("[ERROR] File CSV tidak ditemukan. Gunakan: --input /path/file.csv")


# ============================================================================
# TAHAP 1 - LOAD DATA
# ============================================================================
def load_data(path):
    """
    Membaca CSV mentah dan menampilkan ringkasan awal.
    Pada tahap ini data BELUM diubah apa pun (masih apa adanya).
    """
    df = pd.read_csv(path)
    print(f"   File       : {path}")
    print(f"   Ukuran     : {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"   Kolom      : {list(df.columns)}")

    cek(df.shape[0] > 0, "File berhasil dibaca dan tidak kosong")
    cek("Datetime_start" in df.columns, "Kolom waktu 'Datetime_start' tersedia")
    cek(
        all(k in df.columns for k in PETA_KOLOM),
        "Semua kolom variabel yang dibutuhkan tersedia",
    )
    return df


# ============================================================================
# TAHAP 2 - CLEANING DASAR
# ============================================================================
def bersihkan_dasar(df):
    """
    Cleaning tingkat baris/kolom:
      a. parsing waktu,
      b. membuang timestamp duplikat,
      c. mengurutkan waktu,
      d. membuang kolom yang tidak dipakai.

    Kolom yang dibuang dan alasannya:
      - Source, Device timezone  : konstan (1 nilai) -> tidak informatif
      - Datetime_end             : identik dengan Datetime_start
      - AQI US, AQI CN           : TURUNAN dari PM2.5 (bocor informasi / redundan)
      - Temperature (Fahrenheit) : duplikat Celsius (konversi linear)
      - PM1                      : fraksi dari PM2.5, korelasi > 0.99 (redundan)
    """
    df = df.copy()

    # (a) Parsing waktu. Format asli: "1/1/2025 0:01:00"
    df["datetime"] = pd.to_datetime(df["Datetime_start"], format="%m/%d/%Y %H:%M:%S")
    cek(df["datetime"].isna().sum() == 0, "Semua timestamp berhasil diparsing")

    # (b) Duplikat timestamp -> ambil baris pertama
    n_dup = int(df["datetime"].duplicated().sum())
    print(f"   Timestamp duplikat ditemukan : {n_dup}")
    df = df.drop_duplicates(subset="datetime", keep="first")

    # (c) Urutkan berdasarkan waktu
    df = df.sort_values("datetime").set_index("datetime")

    # (d) Buang kolom tidak terpakai
    kolom_buang = [
        "Source",
        "Device timezone",
        "Datetime_start",
        "Datetime_end",
        "AQI US",
        "AQI CN",
        "Temperature (Fahrenheit)",
        "PM1 (ug/m3)",
    ]
    df = df.drop(columns=[c for c in kolom_buang if c in df.columns])

    # Ganti nama kolom jadi singkat & konsisten
    df = df.rename(columns=PETA_KOLOM)

    cek(df.index.is_monotonic_increasing, "Data terurut naik berdasarkan waktu")
    cek(not df.index.duplicated().any(), "Tidak ada lagi timestamp duplikat")
    cek(
        list(df.columns) == ["pm25", "pm10", "co2", "temp", "hum"],
        "Kolom akhir: pm25, pm10, co2, temp, hum",
    )

    print(f"   Baris setelah cleaning       : {len(df)}")
    print(f"   Rentang waktu                : {df.index.min()} s/d {df.index.max()}")
    print(f"   Nilai kosong (NaN)           : {int(df.isna().sum().sum())}")
    return df


# ============================================================================
# TAHAP 3 - NILAI TIDAK VALID + GAP WAKTU + RESAMPLING PER JAM
# ============================================================================
def siapkan_data_per_jam(df):
    """
    Tiga pekerjaan:

    1) SATURASI SENSOR
       Nilai PM2.5 = 1798 dan PM10 = 2000 adalah batas atas alat. Angka ini
       muncul berulang-ulang persis sama -> alat "mentok", bukan nilai asli.
       Nilai seperti ini ditandai NaN agar tidak menarik centroid klaster.

    2) RESAMPLING 15 MENIT -> 1 JAM
       Rata-rata tiap jam. Data 15 menit terlalu "ramai" untuk pola harian,
       dan 1 jam adalah satuan baku pada studi kualitas udara.

    3) GAP WAKTU
       Setelah resampling, sumbu waktu dilengkapi (reindex) supaya jam yang
       benar-benar tidak ada datanya muncul sebagai NaN, bukan hilang diam-diam.
       Celah pendek (<= 2 jam) diisi interpolasi linear; celah panjang dibiarkan.
    """
    df = df.copy()

    # --- (1) Tandai saturasi sensor ---
    mask_saturasi = pd.Series(False, index=df.index)
    for kolom, batas in BATAS_SATURASI.items():
        if kolom in df.columns:
            mask_saturasi |= df[kolom] >= batas
    n_saturasi = int(mask_saturasi.sum())
    print(f"   Bacaan saturasi sensor (mentok batas alat) : {n_saturasi}")

    kolom_terdampak = [k for k in BATAS_SATURASI if k in df.columns]
    df.loc[mask_saturasi, kolom_terdampak] = np.nan

    # --- (2) Resampling per jam ---
    per_jam = df.resample("h").mean()
    print(f"   Jumlah jam setelah resampling              : {len(per_jam)}")

    # --- (3) Lengkapi sumbu waktu + interpolasi celah pendek ---
    grid = pd.date_range(
        per_jam.index.min().floor("h"), per_jam.index.max().floor("h"), freq="h"
    )
    per_jam = per_jam.reindex(grid)

    n_kosong_awal = int(per_jam["pm25"].isna().sum())
    per_jam = per_jam.interpolate(
        method="time", limit=MAKS_JAM_INTERPOLASI, limit_area="inside"
    )
    n_kosong_akhir = int(per_jam["pm25"].isna().sum())

    print(f"   Jam tanpa data (sebelum interpolasi)       : {n_kosong_awal}")
    print(f"   Jam tanpa data (setelah interpolasi <= {MAKS_JAM_INTERPOLASI} jam): {n_kosong_akhir}")

    cek(
        len(per_jam) == len(grid),
        f"Sumbu waktu lengkap dan kontinu ({len(grid)} jam)",
    )
    cek(
        per_jam.index.to_series().diff().dropna().dt.total_seconds().eq(3600).all(),
        "Jarak antar baris tepat 1 jam",
    )
    pm25_ada = per_jam["pm25"].dropna()
    cek(
        pm25_ada.ge(0).all(),
        f"Tidak ada nilai PM2.5 negatif (dari {len(pm25_ada)} jam berisi data)",
    )
    pasangan = per_jam[["pm25", "pm10"]].dropna()
    cek(
        pasangan["pm10"].ge(pasangan["pm25"]).all(),
        f"Konsisten secara fisika: PM10 >= PM2.5 ({len(pasangan)} jam)",
    )
    return per_jam


# ============================================================================
# TAHAP 4 - AGREGASI HARIAN (FEATURE ENGINEERING)
# ============================================================================
def buat_fitur_harian(per_jam):
    """
    Mengubah data per jam menjadi matriks: 1 BARIS = 1 HARI.

    Fitur clustering (3 variabel pencemar):
        pm25_mean : rata-rata PM2.5 harian (ug/m3)  -> partikel halus
        pm10_mean : rata-rata PM10 harian  (ug/m3)  -> partikel kasar
        co2_mean  : rata-rata CO2 harian   (ppm)    -> gas, indikator ventilasi

    Fitur deskriptif (hanya untuk menjelaskan klaster):
        pm25_max, pm25_std, temp_mean, hum_mean

    Aturan kelengkapan: hanya hari dengan 24 jam lengkap yang dipakai.
    Alasannya, vektor 3 dimensi butuh semua komponen; hari bolong akan
    menghasilkan jarak yang tidak bisa dibandingkan dengan hari lain.
    """
    per_jam = per_jam.copy()
    per_jam["tanggal"] = per_jam.index.date
    per_jam["jam"] = per_jam.index.hour

    g = per_jam.groupby("tanggal")
    harian = pd.DataFrame(
        {
            "pm25_mean": g["pm25"].mean(),
            "pm25_max": g["pm25"].max(),
            "pm25_std": g["pm25"].std(),
            "pm10_mean": g["pm10"].mean(),
            "co2_mean": g["co2"].mean(),
            "temp_mean": g["temp"].mean(),
            "hum_mean": g["hum"].mean(),
            "n_jam": g["pm25"].count(),  # jumlah jam yang ada datanya
        }
    )
    harian.index = pd.to_datetime(harian.index)
    harian.index.name = "tanggal"

    n_total = len(harian)
    harian_lengkap = harian[harian["n_jam"] == 24].drop(columns="n_jam")
    n_dipakai = len(harian_lengkap)

    print(f"   Hari dalam rentang data      : {n_total}")
    print(f"   Hari dengan 24 jam lengkap   : {n_dipakai}")
    print(f"   Hari dibuang (data bolong)   : {n_total - n_dipakai}")

    cek(n_dipakai >= 30, f"Sampel cukup untuk clustering ({n_dipakai} hari)")
    cek(
        harian_lengkap.isna().sum().sum() == 0,
        "Matriks fitur harian bebas nilai kosong",
    )
    cek(
        (harian_lengkap[FITUR_KLASTER] > 0).all().all(),
        "Semua fitur clustering bernilai positif (syarat transformasi log)",
    )
    cek(
        harian_lengkap.index.is_unique,
        "Satu baris = satu tanggal (tidak ada tanggal ganda)",
    )
    cek(
        set(FITUR_KLASTER + FITUR_DESKRIPTIF).issubset(harian_lengkap.columns),
        "Fitur clustering dan fitur deskriptif tersedia lengkap",
    )
    return harian_lengkap


# ============================================================================
# TAHAP 5 - TRANSFORMASI (LOG + STANDARDISASI)
# ============================================================================
def transformasi(harian, fitur=FITUR_KLASTER):
    """
    Dua langkah wajib sebelum menghitung jarak Euclidean:

    1) LOG1P  : x -> ln(1 + x)
       Distribusi PM2.5 sangat menceng ke kanan (mean 43, max 133, median 41).
       Tanpa log, beberapa hari tercemar akan mendominasi jarak dan
       menghasilkan satu klaster raksasa + beberapa outlier.
       log1p dipakai (bukan log biasa) karena aman untuk nilai 0.

    2) Z-SCORE : z = (x - mean) / std
       PM2.5 bersatuan ug/m3 (rentang puluhan), CO2 bersatuan ppm (rentang
       ratusan). Tanpa standardisasi, CO2 akan mengalahkan PM2.5 semata-mata
       karena satuannya lebih besar. Setelah z-score, ketiga variabel
       setara: mean = 0, std = 1.
    """
    mentah = harian[fitur].copy()
    log = np.log1p(mentah)
    Z = StandardScaler().fit_transform(log)

    print("   Statistik sebelum transformasi:")
    print(mentah.describe().round(2).to_string().replace("\n", "\n   "))
    print("\n   Statistik setelah log1p + z-score:")
    print(pd.DataFrame(Z, columns=fitur, index=mentah.index).describe().round(3)
          .to_string().replace("\n", "\n   "))

    cek(np.isfinite(Z).all(), "Matriks hasil transformasi bebas NaN/inf")
    cek(
        np.allclose(Z.mean(axis=0), 0, atol=1e-9),
        "Rata-rata tiap kolom setelah z-score = 0",
    )
    cek(
        np.allclose(Z.std(axis=0, ddof=0), 1, atol=1e-9),
        "Standar deviasi tiap kolom setelah z-score = 1",
    )
    return mentah, pd.DataFrame(Z, columns=fitur, index=mentah.index), Z


# ============================================================================
# TAHAP 6 - PEMILIHAN METODE LINKAGE
# ============================================================================
def evaluasi_linkage(X, metode_list=METODE_LINKAGE):
    """
    Membandingkan 4 metode linkage memakai COPHENETIC CORRELATION.

    Cophenetic correlation = korelasi Pearson antara:
      - jarak asli antar objek (pdist), dan
      - jarak pada dendrogram (tinggi saat dua objek pertama kali bergabung).
    Nilai mendekati 1 = dendrogram sangat setia merepresentasikan jarak asli.

    Catatan: nilai tinggi TIDAK otomatis berarti klaster bagus. Single linkage
    sering mendapat nilai tinggi justru karena efek "chaining" (klaster
    memanjang berisi outlier). Karena itu hasil ini dipakai sebagai
    pertimbangan, bukan satu-satunya penentu.
    """
    jarak = pdist(X, metric="euclidean")
    baris = []
    for m in metode_list:
        Z = linkage(X, method=m, metric="euclidean")
        c, _ = cophenet(Z, jarak)
        # Sebagai bukti tambahan, lihat ukuran klaster bila dipotong k=3.
        # Linkage yang "chaining" akan menghasilkan satu klaster raksasa +
        # satu-dua klaster berisi 1 objek (singleton).
        ukuran = np.bincount(fcluster(Z, t=3, criterion="maxclust"))[1:]
        baris.append(
            {
                "linkage": m,
                "cophenetic_corr": round(float(c), 4),
                "ukuran_klaster_jika_k3": "-".join(str(int(u)) for u in sorted(ukuran)),
            }
        )

    hasil = pd.DataFrame(baris).sort_values("cophenetic_corr", ascending=False)
    print(hasil.to_string(index=False).replace("\n", "\n   "))

    cek(
        hasil["cophenetic_corr"].between(-1, 1).all(),
        "Semua nilai cophenetic correlation berada di rentang [-1, 1]",
    )
    cek(
        set(hasil["linkage"]) == set(metode_list),
        "Keempat metode linkage berhasil dihitung",
    )
    return hasil


# ============================================================================
# TAHAP 7 - PEMILIHAN JUMLAH KLASTER (k)
# ============================================================================
def evaluasi_k(X, Z, k_min=K_MIN, k_max=K_MAX):
    """
    Menghitung tiga indeks validitas internal untuk setiap k:

    a) SILHOUETTE  (rentang -1..1, MAKIN TINGGI MAKIN BAIK)
       s(i) = (b - a) / max(a, b)
       a = jarak rata-rata ke anggota klaster sendiri
       b = jarak rata-rata ke klaster tetangga terdekat
       Tafsiran kasar: >0.5 struktur kuat, 0.25-0.5 struktur lemah-tapi-nyata,
       <0.25 hampir tidak ada struktur.

    b) DAVIES-BOULDIN (>= 0, MAKIN KECIL MAKIN BAIK)
       Rasio sebaran dalam klaster terhadap jarak antar pusat klaster.

    c) CALINSKI-HARABAS (MAKIN BESAR MAKIN BAIK)
       Rasio varians ANTAR klaster terhadap varians DALAM klaster,
       sudah dikoreksi jumlah klaster dan jumlah sampel.

    Ketiga indeks dihitung pada matriks yang SAMA dengan yang dipakai
    clustering (hasil log1p + z-score).
    """
    k_max = min(k_max, len(X) - 1)
    baris = []
    for k in range(k_min, k_max + 1):
        label = fcluster(Z, t=k, criterion="maxclust")
        n_klaster = len(np.unique(label))
        if n_klaster < 2:
            continue
        baris.append(
            {
                "k": k,
                "n_klaster_terbentuk": n_klaster,
                "ukuran_min": int(np.bincount(label)[1:].min()),
                "ukuran_max": int(np.bincount(label)[1:].max()),
                "silhouette": round(float(silhouette_score(X, label)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X, label)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X, label)), 2),
            }
        )
    hasil = pd.DataFrame(baris)
    print(hasil.to_string(index=False).replace("\n", "\n   "))

    cek(
        hasil["silhouette"].between(-1, 1).all(),
        "Nilai silhouette valid (-1 s/d 1) untuk semua k",
    )
    cek(
        (hasil["davies_bouldin"] >= 0).all(),
        "Nilai Davies-Bouldin tidak negatif",
    )
    cek(
        hasil["ukuran_min"].gt(0).all(),
        "Setiap k menghasilkan klaster yang semuanya terisi",
    )
    return hasil


def pilih_k(df_k, k_min_pilihan=3):
    """
    Aturan pemilihan k (dibuat eksplisit supaya tidak "pilih yang paling bagus
    di mata"):

      Kandidat = k >= 3, karena k=2 pada data ini hanya memisahkan
      sekelompok kecil hari tercemar dari sisanya -> tidak informatif.

      Di antara kandidat, ambil yang Calinski-Harabasz-nya TERTINGGI.
      CH dipilih sebagai kriteria utama karena paling stabil terhadap
      bentuk klaster dan sudah menghukum klaster yang terlalu banyak.
      Silhouette & Davies-Bouldin dipakai sebagai pembanding/penguat.
    """
    kandidat = df_k[df_k["k"] >= k_min_pilihan]
    if kandidat.empty:
        kandidat = df_k
    terbaik = kandidat.sort_values("calinski_harabasz", ascending=False).iloc[0]
    return int(terbaik["k"])


def analisis_gap(Z, k_maks=10):
    """
    Diagnostik tambahan: mencari "siku" dendrogram.

    Setiap baris Z adalah satu penggabungan, urut naik berdasarkan tinggi.
    Jika ada LONJAKAN tinggi yang besar di antara dua penggabungan, berarti
    dua kelompok yang bergabung saat itu memang sudah sangat berbeda.
    Titik potong terbaik adalah tepat di bawah lonjakan tersebut.

    Untuk baris ke-i (0-based), jumlah klaster bila memotong tepat di atasnya
    adalah n - i. Jadi lonjakan pada baris i menyarankan k = n - i.
    """
    n = Z.shape[0] + 1
    tinggi = Z[:, 2]
    baris = []
    for i in range(1, len(tinggi)):
        k = n - i
        if 2 <= k <= k_maks:
            baris.append(
                {
                    "k_jika_dipotong_di_sini": k,
                    "tinggi_bawah": round(float(tinggi[i - 1]), 3),
                    "tinggi_atas": round(float(tinggi[i]), 3),
                    "rasio_lonjakan": round(float(tinggi[i] / tinggi[i - 1]), 3),
                }
            )
    hasil = pd.DataFrame(baris).sort_values("rasio_lonjakan", ascending=False)
    print("   Lonjakan tinggi penggabungan terbesar (kandidat siku dendrogram):")
    print(hasil.head(5).to_string(index=False).replace("\n", "\n   "))
    return hasil


# ============================================================================
# TAHAP 8 - PEMBENTUKAN MODEL FINAL
# ============================================================================
def bentuk_klaster(Z, X, k):
    """
    Memotong dendrogram pada k klaster (criterion='maxclust') lalu
    MENOMORI ULANG klaster berdasarkan rata-rata PM2.5:

        1 = PM2.5 terendah  -> "Bersih"
        2 = menengah        -> "Sedang"
        3 = tertinggi       -> "Tercemar"

    Penomoran ulang ini penting: label keluaran fcluster bersifat arbitrer,
    sehingga tanpa penomoran ulang "klaster 1" bisa berarti apa saja dan
    hasil antar-run tidak bisa dibandingkan.
    """
    label = fcluster(Z, t=k, criterion="maxclust")

    cek(len(np.unique(label)) == k, f"Terbentuk tepat {k} klaster")
    cek(len(label) == len(X), "Jumlah label sama dengan jumlah hari")

    # Penomoran ulang berdasarkan rata-rata PM2.5 (kolom pertama = pm25_mean)
    urutan = np.argsort([X[label == c, 0].mean() for c in range(1, k + 1)]) + 1
    peta = {lama: baru for baru, lama in enumerate(urutan, start=1)}
    label_baru = np.array([peta[l] for l in label])

    cek(
        set(np.unique(label_baru)) == set(range(1, k + 1)),
        "Nomor klaster berurutan 1..k setelah penomoran ulang",
    )
    cek(
        np.all(np.diff([X[label_baru == c, 0].mean() for c in range(1, k + 1)]) > 0),
        "Rata-rata PM2.5 naik seiring nomor klaster (1 = paling bersih)",
    )
    return label_baru


# ============================================================================
# TAHAP 9 - EVALUASI FINAL
# ============================================================================
def evaluasi_final(X, label, Z):
    """
    Evaluasi menyeluruh pada model final:
      - tiga indeks validitas (silhouette, DB, CH),
      - cophenetic correlation model final,
      - ukuran & komposisi tiap klaster,
      - silhouette per hari (untuk mendeteksi hari yang "ragu").
    """
    sil = float(silhouette_score(X, label))
    db = float(davies_bouldin_score(X, label))
    ch = float(calinski_harabasz_score(X, label))
    coph, _ = cophenet(Z, pdist(X, metric="euclidean"))

    print(f"   Silhouette         : {sil:.4f}")
    print(f"   Davies-Bouldin     : {db:.4f}")
    print(f"   Calinski-Harabasz  : {ch:.2f}")
    print(f"   Cophenetic corr.   : {coph:.4f}")

    cek(sil > 0, "Silhouette positif: objek lebih dekat ke klasternya sendiri")
    cek(db > 0, "Davies-Bouldin bernilai positif")
    cek(ch > 0, "Calinski-Harabasz bernilai positif")
    cek(
        len(np.unique(label)) >= 2,
        "Model final punya minimal 2 klaster",
    )

    metrik = pd.DataFrame(
        [
            {
                "metrik": "silhouette",
                "nilai": round(sil, 4),
                "arah_interpretasi": "makin tinggi makin baik (maks 1)",
            },
            {
                "metrik": "davies_bouldin",
                "nilai": round(db, 4),
                "arah_interpretasi": "makin kecil makin baik (min 0)",
            },
            {
                "metrik": "calinski_harabasz",
                "nilai": round(ch, 2),
                "arah_interpretasi": "makin besar makin baik",
            },
            {
                "metrik": "cophenetic_corr",
                "nilai": round(float(coph), 4),
                "arah_interpretasi": "makin dekat 1, dendrogram makin setia",
            },
        ]
    )
    return metrik


# ============================================================================
# TAHAP 10 - VISUALISASI
# ============================================================================
def plot_distribusi(mentah, path):
    """Histogram data mentah: memperlihatkan kemencengan (alasan log1p)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, kolom, warna in zip(
        axes, FITUR_KLASTER, ["tab:blue", "tab:orange", "tab:green"]
    ):
        sns.histplot(mentah[kolom], bins=30, ax=ax, color=warna, kde=True)
        ax.set_title(f"Distribusi {kolom}")
        ax.set_xlabel(kolom)
        ax.set_ylabel("Jumlah hari")
    fig.suptitle("Sebaran fitur harian sebelum transformasi (menceng ke kanan)",
                 fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pola_waktu(per_jam, path):
    """Pola rata-rata PM2.5 per jam dan per bulan (EDA)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    per_jam.groupby(per_jam.index.hour)["pm25"].mean().plot(
        ax=axes[0], marker="o", color="tab:blue"
    )
    axes[0].set_title("Rata-rata PM2.5 per jam")
    axes[0].set_xlabel("Jam")
    axes[0].set_ylabel("PM2.5 (ug/m3)")
    axes[0].set_xticks(range(0, 24, 2))

    bulan = per_jam.groupby(per_jam.index.month)["pm25"].mean()
    axes[1].bar([BULAN_ID[b] for b in bulan.index], bulan.values, color="tab:orange")
    axes[1].set_title("Rata-rata PM2.5 per bulan (2025)")
    axes[1].set_xlabel("Bulan")
    axes[1].set_ylabel("PM2.5 (ug/m3)")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dendrogram(Z, label, k, linkage_name, path):
    """
    Dua panel:
      kiri  : dendrogram penuh (tanpa label daun, 221 daun terlalu rapat)
      kanan : dendrogram dipotong 30 daun terakhir supaya bentuknya terbaca
    Garis putus-putus merah = tinggi pemotongan untuk memperoleh k klaster.
    """
    n = Z.shape[0] + 1
    tinggi_potong = (Z[n - k - 1, 2] + Z[n - k, 2]) / 2

    fig, axes = plt.subplots(2, 1, figsize=(13, 11))

    dendrogram(
        Z,
        ax=axes[0],
        no_labels=True,
        color_threshold=tinggi_potong,
        above_threshold_color="grey",
    )
    axes[0].axhline(tinggi_potong, color="red", ls="--", lw=1.2,
                    label=f"Pemotongan k={k} (tinggi {tinggi_potong:.2f})")
    axes[0].set_title(f"Dendrogram penuh - Ward linkage ({n} hari)")
    axes[0].set_xlabel("Hari (indeks)")
    axes[0].set_ylabel("Jarak penggabungan (Ward)")
    axes[0].legend(loc="upper right")

    dendrogram(
        Z,
        ax=axes[1],
        truncate_mode="lastp",
        p=30,
        show_leaf_counts=True,
        leaf_rotation=90,
        leaf_font_size=8,
        color_threshold=tinggi_potong,
        above_threshold_color="grey",
    )
    axes[1].axhline(tinggi_potong, color="red", ls="--", lw=1.2)
    axes[1].set_title("Dendrogram diringkas (30 penggabungan terakhir)")
    axes[1].set_xlabel("Kelompok hari (angka dalam kurung = jumlah anggota)")
    axes[1].set_ylabel("Jarak penggabungan (Ward)")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_evaluasi_linkage(df_link, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=df_link, x="linkage", y="cophenetic_corr", ax=ax,
                hue="linkage", palette="Blues_d", legend=False)
    for i, v in enumerate(df_link["cophenetic_corr"]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Cophenetic correlation tiap metode linkage")
    ax.set_xlabel("Metode linkage")
    ax.set_ylabel("Cophenetic correlation")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_evaluasi_k(df_k, k_terpilih, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    pasangan = [
        ("silhouette", "Silhouette (makin tinggi makin baik)", "tab:green"),
        ("davies_bouldin", "Davies-Bouldin (makin kecil makin baik)", "tab:red"),
        ("calinski_harabasz", "Calinski-Harabasz (makin besar makin baik)", "tab:blue"),
    ]
    for ax, (kolom, judul, warna) in zip(axes, pasangan):
        ax.plot(df_k["k"], df_k[kolom], "o-", color=warna)
        ax.axvline(k_terpilih, color="grey", ls="--", lw=1,
                   label=f"k terpilih = {k_terpilih}")
        ax.set_title(judul, fontsize=10)
        ax.set_xlabel("Jumlah klaster (k)")
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_silhouette(X, label, path):
    """Silhouette plot: memperlihatkan kualitas tiap hari dalam klasternya."""
    sil_per_objek = silhouette_samples(X, label)
    n_klaster = len(np.unique(label))
    palet = sns.color_palette("Set2", n_colors=n_klaster)

    fig, ax = plt.subplots(figsize=(8, 6))
    y_bawah = 10
    for i, c in enumerate(range(1, n_klaster + 1)):
        nilai = np.sort(sil_per_objek[label == c])
        y_atas = y_bawah + len(nilai)
        ax.fill_betweenx(
            np.arange(y_bawah, y_atas), 0, nilai, facecolor=palet[i], alpha=0.8
        )
        ax.text(-0.05, y_bawah + 0.5 * len(nilai),
                f"Klaster {c}\n(n={len(nilai)})", fontsize=9, va="center")
        y_bawah = y_atas + 10

    rata = sil_per_objek.mean()
    ax.axvline(rata, color="red", ls="--", lw=1.2,
               label=f"Rata-rata = {rata:.3f}")
    ax.set_xlim(-0.3, 1)
    ax.set_yticks([])
    ax.set_xlabel("Nilai silhouette")
    ax.set_title("Silhouette plot per hari")
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pca(X, label, path):
    """Proyeksi PCA 2D untuk melihat pemisahan klaster secara visual."""
    pca = PCA(n_components=2, random_state=42)
    P = pca.fit_transform(X)
    ev = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for c in sorted(np.unique(label)):
        m = label == c
        ax.scatter(P[m, 0], P[m, 1], s=35, alpha=0.75, label=f"Klaster {c} (n={m.sum()})")
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% varians)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% varians)")
    ax.set_title(f"Proyeksi PCA 2D (total {ev.sum():.1f}% varians)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_profil(per_jam, hasil, X_df, path):
    """
    Panel kiri : pola PM2.5 per jam untuk tiap klaster (sidik jari harian).
    Panel kanan: centroid klaster pada ruang fitur terstandar (z-score).
                 Nilai positif = di atas rata-rata, negatif = di bawah rata-rata.
    """
    per_jam = per_jam.copy()
    peta_tanggal = pd.Series(hasil["klaster"].values, index=hasil.index)
    per_jam["klaster"] = per_jam.index.normalize().map(peta_tanggal)
    per_jam = per_jam.dropna(subset=["klaster"])

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.55, 1]}
    )

    # --- Panel kiri: pola harian ---
    palet = sns.color_palette("Set2", n_colors=int(hasil["klaster"].max()))
    for i, (c, sub) in enumerate(per_jam.groupby("klaster")):
        pola = sub.groupby(sub.index.hour)["pm25"].mean()
        axes[0].plot(
            pola.index, pola.values, marker="o", lw=2.5,
            color=palet[int(c) - 1], label=f"Klaster {int(c)}",
        )
    axes[0].axhline(15, color="grey", ls=":", lw=1,
                    label="Panduan harian WHO 15 ug/m3")
    axes[0].set_title("Pola harian PM2.5 tiap klaster")
    axes[0].set_xlabel("Jam")
    axes[0].set_ylabel("PM2.5 (ug/m3)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(fontsize=8)

    # --- Panel kanan: centroid pada ruang terstandar ---
    centroid = (
        X_df.assign(klaster=hasil["klaster"].values)
        .groupby("klaster")[FITUR_KLASTER]
        .mean()
    )
    sns.heatmap(
        centroid,
        ax=axes[1],
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        cbar_kws={"label": "z-score rata-rata klaster"},
        linewidths=0.5,
        linecolor="white",
    )
    axes[1].set_title("Centroid klaster (z-score)\npositif = di atas rata-rata")
    axes[1].set_xlabel("Fitur")
    axes[1].set_ylabel("Klaster")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_sebaran(harian_klaster, path):
    """
    Scatter plot sebaran data harian pada bidang 2D untuk setiap pasangan fitur.

    Dua baris:
      - atas  : diwarnai menurut klaster  -> melihat apakah klaster terpisah
      - bawah : diwarnai menurut bulan    -> melihat pergeseran musiman
    Tanda X besar = centroid (pusat) tiap klaster.
    """
    pasangan = [
        ("pm25_mean", "pm10_mean"),
        ("pm25_mean", "co2_mean"),
        ("pm10_mean", "co2_mean"),
    ]
    palet_klaster = sns.color_palette("Set2", n_colors=int(harian_klaster["klaster"].max()))
    bulan_unik = sorted(harian_klaster.index.month.unique())
    cmap = plt.get_cmap("viridis")
    warna_bulan = {b: cmap(i / max(len(bulan_unik) - 1, 1)) for i, b in enumerate(bulan_unik)}

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))

    for j, (fx, fy) in enumerate(pasangan):
        # --- baris atas: per klaster ---
        ax = axes[0, j]
        for c in sorted(harian_klaster["klaster"].unique()):
            sub = harian_klaster[harian_klaster["klaster"] == c]
            ax.scatter(sub[fx], sub[fy], s=26, alpha=0.65,
                       color=palet_klaster[int(c) - 1],
                       edgecolor="none", label=f"Klaster {int(c)}")
        # centroid
        for c in sorted(harian_klaster["klaster"].unique()):
            sub = harian_klaster[harian_klaster["klaster"] == c]
            ax.scatter(sub[fx].mean(), sub[fy].mean(), marker="X", s=220,
                       color=palet_klaster[int(c) - 1], edgecolor="black",
                       linewidth=1.2, zorder=5)
        ax.set_xlabel(f"{fx} (µg/m³)" if "pm" in fx else f"{fx} (ppm)")
        ax.set_ylabel(f"{fy} (µg/m³)" if "pm" in fy else f"{fy} (ppm)")
        ax.set_title(f"{fx} vs {fy} — per klaster", fontsize=10)
        if j == 0:
            ax.legend(fontsize=8, loc="upper left")

        # --- baris bawah: per bulan ---
        ax = axes[1, j]
        for b in bulan_unik:
            sub = harian_klaster[harian_klaster.index.month == b]
            ax.scatter(sub[fx], sub[fy], s=26, alpha=0.75,
                       color=warna_bulan[b], edgecolor="none",
                       label=BULAN_ID[b] if j == 0 else None)
        ax.set_xlabel(f"{fx} (µg/m³)" if "pm" in fx else f"{fx} (ppm)")
        ax.set_ylabel(f"{fy} (µg/m³)" if "pm" in fy else f"{fy} (ppm)")
        ax.set_title(f"{fx} vs {fy} — per bulan", fontsize=10)
        if j == 0:
            ax.legend(fontsize=7, ncol=3, loc="upper left", title="Bulan")

    fig.suptitle(
        "Sebaran data harian Benowo (1 titik = 1 hari)\n"
        "atas: diwarnai per klaster  |  bawah: diwarnai per bulan",
        fontweight="bold", fontsize=12,
    )
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_3d(harian_klaster, path):
    """
    Sebaran 3 dimensi (PM2.5 x PM10 x CO2) supaya terlihat bentuk awan data
    secara utuh. Tiga sudut pandang berbeda ditampilkan berdampingan.
    """
    palet = sns.color_palette("Set2", n_colors=int(harian_klaster["klaster"].max()))
    sudut = [(18, 30), (18, 120), (18, 210)]

    fig = plt.figure(figsize=(17, 5.5))
    for i, (elev, azim) in enumerate(sudut, start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        for c in sorted(harian_klaster["klaster"].unique()):
            sub = harian_klaster[harian_klaster["klaster"] == c]
            ax.scatter(sub["pm25_mean"], sub["pm10_mean"], sub["co2_mean"],
                       s=16, alpha=0.65, color=palet[int(c) - 1],
                       edgecolor="none", label=f"Klaster {int(c)}")
        ax.set_xlabel("PM2.5 (µg/m³)", fontsize=8, labelpad=2)
        ax.set_ylabel("PM10 (µg/m³)", fontsize=8, labelpad=2)
        ax.set_zlabel("CO2 (ppm)", fontsize=8, labelpad=2)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 0.7))
        ax.set_title(f"Tampak {i} (azimut {azim}°)", fontsize=10)
        if i == 1:
            ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Sebaran 3D data harian (PM2.5 × PM10 × CO2) dari tiga sudut pandang",
                 fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(X_df, label, path):
    """Heatmap z-score tiap hari, diurutkan per klaster."""
    urut = np.argsort(label, kind="stable")
    data = X_df.iloc[urut]

    fig, ax = plt.subplots(figsize=(6.5, 9))
    sns.heatmap(
        data,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        cbar_kws={"label": "z-score"},
        yticklabels=False,
    )
    # garis pemisah antar klaster
    batas = np.cumsum(np.bincount(label)[1:])[:-1]
    for b in batas:
        ax.axhline(b, color="black", lw=1.5)
    ax.set_title("Matriks fitur terstandar per hari\n(diurutkan per klaster)")
    ax.set_xlabel("Fitur")
    ax.set_ylabel("Hari (diurutkan)")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_boxplot(harian_klaster, path):
    """Sebaran tiap variabel (termasuk suhu & kelembapan) per klaster."""
    kolom = FITUR_KLASTER + ["temp_mean", "hum_mean"]
    fig, axes = plt.subplots(1, len(kolom), figsize=(4 * len(kolom), 4))
    for ax, k in zip(axes, kolom):
        sns.boxplot(data=harian_klaster, x="klaster", y=k, ax=ax,
                    hue="klaster", palette="Set2", legend=False)
        ax.set_title(k, fontsize=10)
        ax.set_xlabel("Klaster")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_timeline(harian_klaster, path):
    """Sebaran klaster sepanjang waktu + komposisi per bulan."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [2, 1]})

    warna = sns.color_palette("Set2", n_colors=harian_klaster["klaster"].nunique())
    for c in sorted(harian_klaster["klaster"].unique()):
        sub = harian_klaster[harian_klaster["klaster"] == c]
        axes[0].scatter(sub.index, [c] * len(sub), s=18, color=warna[int(c) - 1],
                        alpha=0.8, label=f"Klaster {int(c)}")
    axes[0].set_yticks(sorted(harian_klaster["klaster"].unique()))
    axes[0].set_ylabel("Klaster")
    axes[0].set_title("Klaster tiap hari sepanjang periode")
    axes[0].legend(fontsize=8, loc="upper right")

    komposisi = pd.crosstab(
        harian_klaster.index.month.map(BULAN_ID), harian_klaster["klaster"]
    )
    komposisi = komposisi.reindex([BULAN_ID[m] for m in sorted(harian_klaster.index.month.unique())])
    komposisi.plot(kind="bar", stacked=True, ax=axes[1], color=warna, width=0.7)
    axes[1].set_title("Komposisi klaster per bulan")
    axes[1].set_xlabel("Bulan")
    axes[1].set_ylabel("Jumlah hari")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(fontsize=8, title="Klaster")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Hierarchical clustering kualitas udara harian Benowo"
    )
    ap.add_argument("--input", "-i", default=None, help="Path CSV (default: cari otomatis)")
    ap.add_argument("--output", "-o", default="hasil_hierarchical_benowo",
                    help="Folder output (default: hasil_hierarchical_benowo)")
    ap.add_argument("--k", type=int, default=None, help="Jumlah klaster (default: otomatis)")
    ap.add_argument("--linkage", default="ward",
                    choices=list(METODE_LINKAGE), help="Metode linkage (default: ward)")
    ap.add_argument("--show", action="store_true", help="Tampilkan gambar di layar")
    args, _ = ap.parse_known_args(argv)

    os.makedirs(args.output, exist_ok=True)
    path_csv = cari_file_input(args.input)
    out = args.output

    def p(nama):
        return os.path.join(out, nama)

    # ---------------- TAHAP 1 ----------------
    tahap(1, "LOAD DATA MENTAH")
    df_mentah = load_data(path_csv)

    # ---------------- TAHAP 2 ----------------
    tahap(2, "CLEANING DASAR (duplikat, urutan waktu, kolom redundan)")
    df = bersihkan_dasar(df_mentah)

    # ---------------- TAHAP 3 ----------------
    tahap(3, "NILAI TIDAK VALID + GAP WAKTU + RESAMPLING PER JAM")
    per_jam = siapkan_data_per_jam(df)

    # ---------------- TAHAP 4 ----------------
    tahap(4, "AGREGASI HARIAN (1 baris = 1 hari)")
    harian = buat_fitur_harian(per_jam)

    # ---------------- TAHAP 5 ----------------
    tahap(5, "TRANSFORMASI LOG1P + STANDARDISASI Z-SCORE")
    mentah, X_df, X = transformasi(harian)
    mentah.to_csv(p("fitur_harian_asli.csv"))
    X_df.round(6).to_csv(p("fitur_harian_terstandar.csv"))

    # ---------------- TAHAP 6 ----------------
    tahap(6, "EVALUASI METODE LINKAGE (cophenetic correlation)")
    df_link = evaluasi_linkage(X)
    df_link.to_csv(p("evaluasi_linkage.csv"), index=False)
    plot_evaluasi_linkage(df_link, p("04_evaluasi_linkage.png"))

    metode = args.linkage
    print(f"\n   Metode dipakai : {metode.upper()}")
    print(
        "   Alasan: Ward meminimalkan kenaikan varians dalam klaster sehingga\n"
        "   menghasilkan klaster yang kompak dan seimbang (lihat kolom\n"
        "   'ukuran_klaster_jika_k3': Ward = 55-59-107, sedangkan average\n"
        "   menyisakan klaster berisi 1 hari dan single hampir seluruhnya\n"
        "   menyatu jadi satu klaster). Average/single memang sering lebih tinggi\n"
        "   cophenetic correlation-nya, tetapi klaster yang terbentuk adalah\n"
        "   efek 'chaining' dan tidak bisa diinterpretasi."
    )
    Z = linkage(X, method=metode, metric="euclidean")

    # ---------------- TAHAP 7 ----------------
    tahap(7, "PEMILIHAN JUMLAH KLASTER (k)")
    df_k = evaluasi_k(X, Z)
    df_k.to_csv(p("evaluasi_k.csv"), index=False)

    k = args.k if args.k else pilih_k(df_k)
    print(f"\n   k terpilih : {k}")
    df_gap = analisis_gap(Z)
    df_gap.to_csv(p("analisis_gap_dendrogram.csv"), index=False)
    plot_evaluasi_k(df_k, k, p("05_evaluasi_k.png"))

    # ---------------- TAHAP 8 ----------------
    tahap(8, "PEMBENTUKAN KLASTER FINAL")
    label = bentuk_klaster(Z, X, k)
    ukuran = np.bincount(label)[1:]
    for c in range(1, k + 1):
        print(f"   Klaster {c}: {ukuran[c - 1]} hari")

    # ---------------- TAHAP 9 ----------------
    tahap(9, "EVALUASI KUALITAS KLASTER")
    metrik = evaluasi_final(X, label, Z)
    metrik.to_csv(p("metrik_akhir.csv"), index=False)
    print()
    print(metrik.to_string(index=False).replace("\n", "\n   "))

    # ---------------- TAHAP 10 ----------------
    tahap(10, "VISUALISASI & PENYIMPANAN HASIL")

    # Gabungkan hasil
    hasil = harian.copy()
    hasil.insert(0, "klaster", label)
    if k == 3:
        hasil["nama_klaster"] = hasil["klaster"].map(NAMA_KLASTER_3)
    else:
        hasil["nama_klaster"] = hasil["klaster"].map(lambda c: f"Klaster {c}")

    # Ringkasan per klaster
    ringkas = (
        hasil.groupby("klaster")
        .agg(
            nama=("nama_klaster", "first"),
            jumlah_hari=("pm25_mean", "size"),
            pm25_mean=("pm25_mean", "mean"),
            pm25_max=("pm25_max", "mean"),
            pm10_mean=("pm10_mean", "mean"),
            co2_mean=("co2_mean", "mean"),
            temp_mean=("temp_mean", "mean"),
            hum_mean=("hum_mean", "mean"),
        )
        .round(2)
    )
    # Jam puncak PM2.5 tiap klaster (dari data per jam)
    peta_tanggal = pd.Series(hasil["klaster"].values, index=hasil.index)
    per_jam_klaster = per_jam.copy()
    per_jam_klaster["klaster"] = per_jam_klaster.index.normalize().map(peta_tanggal)
    per_jam_klaster["jam"] = per_jam_klaster.index.hour
    puncak = (
        per_jam_klaster.dropna(subset=["klaster"])
        .groupby(["klaster", "jam"])["pm25"].mean()
        .groupby(level=0).idxmax()
        .apply(lambda x: x[1])
    )
    ringkas["jam_puncak_pm25"] = puncak.astype(int)
    ringkas["persen"] = (ringkas["jumlah_hari"] / len(hasil) * 100).round(1)
    ringkas.to_csv(p("ringkasan_klaster.csv"))
    hasil.to_csv(p("hasil_klaster.csv"))

    print("\n   Ringkasan klaster:")
    print(ringkas.to_string().replace("\n", "\n   "))

    # Semua gambar
    plot_distribusi(mentah, p("01_distribusi_fitur.png"))
    plot_pola_waktu(per_jam, p("02_pola_waktu.png"))
    plot_dendrogram(Z, label, k, metode, p("03_dendrogram.png"))
    plot_silhouette(X, label, p("06_silhouette.png"))
    plot_pca(X, label, p("07_pca_klaster.png"))
    plot_scatter_sebaran(hasil, p("12_scatter_sebaran.png"))
    plot_scatter_3d(hasil, p("13_scatter_3d.png"))
    plot_profil(per_jam, hasil, X_df, p("08_profil_klaster.png"))
    plot_heatmap(X_df, label, p("09_heatmap_klaster.png"))
    plot_boxplot(hasil, p("10_boxplot_klaster.png"))
    plot_timeline(hasil, p("11_timeline_klaster.png"))

    print(f"\n   Semua file tersimpan di: {os.path.abspath(out)}")
    for f in sorted(os.listdir(out)):
        print(f"      - {f}")

    if args.show:
        import matplotlib.image as mpimg

        for f in sorted(glob.glob(os.path.join(out, "*.png"))):
            fig = plt.figure(figsize=(10, 7))
            fig.suptitle(os.path.basename(f))
            plt.imshow(mpimg.imread(f))
            plt.axis("off")
        plt.show()

    print("\n[SELESAI] Pipeline hierarchical clustering berjalan tanpa error.")
    return hasil, ringkas, metrik


if __name__ == "__main__":
    main()
