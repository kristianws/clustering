#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
KLASIFIKASI KUALITAS UDARA HARIAN DENGAN DECISION TREE
Lokasi  : Benowo, Surabaya  (sensor AirVisual Pro, ID: xv6vmsv)
Dataset : AirQuality_Benowo_xv6vmsv.csv  (resolusi 15 menit, 01/01/2025 - 20/09/2025)
Tujuan  : Memprediksi KATEGORI PM2.5 harian dari variabel lain
          (PM10, CO2, suhu, kelembapan, waktu) menggunakan Decision Tree.
================================================================================

KENAPA TARGETNYA DIBUAT SENDIRI?
    Dataset ini tidak punya kolom label. Label dibentuk dari PM2.5 harian
    memakai ambang baku WHO 2021 (interim target 24 jam):

        <= 25 ug/m3   -> "Baik"          (memenuhi IT-4)
        25 - 37.5     -> "Sedang"        (memenuhi IT-3)
        37.5 - 50     -> "Buruk"         (memenuhi IT-2)
        > 50          -> "Sangat Buruk"  (melampaui IT-2)

    PM2.5 sendiri TIDAK dipakai sebagai fitur (kalau dipakai, model hanya
    mengulang definisi label -> akurasi 100% tapi tidak ada gunanya).
    Pertanyaan yang dijawab model: "seberapa baik kategori PM2.5 bisa
    ditebak dari sensor/variabel lain?"

ALUR (10 tahap):
   1. Load data mentah
   2. Cleaning dasar
   3. Penanganan saturasi sensor, gap waktu, resampling per jam
   4. Feature engineering harian (termasuk pola per waktu)
   5. Pembentukan label (WHO 2021) + cek keseimbangan kelas
   6. Pemisahan data latih/uji (stratified + kronologis)
   7. Tuning hyperparameter (GridSearchCV + StratifiedKFold)
   8. Pelatihan model final & evaluasi pada data uji
   9. Ablasi fitur + perbandingan dengan model lain
  10. Visualisasi & penyimpanan hasil

Cara pakai:
    python3 decision_tree_benowo.py
    python3 decision_tree_benowo.py --input AirQuality_Benowo_xv6vmsv.csv \
                                    --output hasil_decision_tree_benowo
    python3 decision_tree_benowo.py --tanpa-pm10     # uji ablasi saja

Dependensi: pandas, numpy, scikit-learn, matplotlib, seaborn
================================================================================
"""

import argparse
import glob
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titleweight"] = "bold"

# ----------------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------------
NAMA_FILE_DEFAULT = "AirQuality_Benowo_xv6vmsv.csv"
RANDOM_STATE = 42

PETA_KOLOM = {
    "PM2.5 (ug/m3)": "pm25",
    "PM10 (ug/m3)": "pm10",
    "PM1 (ug/m3)": "pm1",
    "CO2 (ppm)": "co2",
    "Temperature (Celsius)": "temp",
    "Humidity (%)": "hum",
}
BATAS_SATURASI = {"pm25": 1798, "pm10": 2000, "pm1": 1798}
MAKS_JAM_INTERPOLASI = 2

# --- Definisi label (WHO 2021, interim target 24 jam) ---
AMBANG_LABEL = [0, 25, 37.5, 50, np.inf]
NAMA_LABEL = ["Baik", "Sedang", "Buruk", "Sangat Buruk"]

# --- Fitur ---
# Semua fitur berbasis PM2.5 sengaja TIDAK dipakai (target leakage).
FITUR_PM10 = [
    "pm10_mean", "pm10_max", "pm10_std", "pm10_range",
    "pm10_pagi", "pm10_siang", "pm10_sore", "pm10_malam",
]
FITUR_LAIN = ["co2_mean", "co2_max", "temp_mean", "temp_max",
              "hum_mean", "hum_min", "jam_puncak_pm10"]
FITUR_WAKTU = ["bulan", "hari", "akhir_pekan"]
FITUR_LENGKAP = FITUR_PM10 + FITUR_LAIN + FITUR_WAKTU
FITUR_TANPA_PM10 = FITUR_LAIN + FITUR_WAKTU

# Pembagian periode untuk fitur pola harian
PERIODE = {
    "pagi": range(5, 11),     # 05.00 - 10.59
    "siang": range(11, 16),   # 11.00 - 15.59
    "sore": range(16, 20),    # 16.00 - 19.59
    "malam": list(range(20, 24)) + list(range(0, 5)),  # 20.00 - 04.59
}

BULAN_ID = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
            7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des"}


# ----------------------------------------------------------------------------
# UTILITAS
# ----------------------------------------------------------------------------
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


def cari_file_input(path_input):
    if path_input and os.path.isfile(path_input):
        return path_input
    for pola in (NAMA_FILE_DEFAULT, "AirQuality_Benowo*.csv", "*.csv"):
        kandidat = sorted(glob.glob(pola))
        if kandidat:
            return kandidat[0]
    sys.exit("[ERROR] File CSV tidak ditemukan. Gunakan: --input /path/file.csv")


# ============================================================================
# TAHAP 1-3 : PREPROCESSING (identik dengan skrip hierarchical clustering)
# ============================================================================
def load_data(path):
    df = pd.read_csv(path)
    print(f"   File   : {path}")
    print(f"   Ukuran : {df.shape[0]} baris x {df.shape[1]} kolom")
    cek(df.shape[0] > 0, "File berhasil dibaca dan tidak kosong")
    cek("Datetime_start" in df.columns, "Kolom waktu tersedia")
    cek(all(k in df.columns for k in PETA_KOLOM), "Kolom variabel lengkap")
    return df


def bersihkan_dasar(df):
    """Parsing waktu, buang duplikat, buang kolom redundan/turunan."""
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["Datetime_start"], format="%m/%d/%Y %H:%M:%S")
    cek(df["datetime"].isna().sum() == 0, "Semua timestamp berhasil diparsing")

    n_dup = int(df["datetime"].duplicated().sum())
    print(f"   Timestamp duplikat : {n_dup}")
    df = df.drop_duplicates(subset="datetime", keep="first")
    df = df.sort_values("datetime").set_index("datetime")

    kolom_buang = ["Source", "Device timezone", "Datetime_start", "Datetime_end",
                   "AQI US", "AQI CN", "Temperature (Fahrenheit)", "PM1 (ug/m3)"]
    df = df.drop(columns=[c for c in kolom_buang if c in df.columns])
    df = df.rename(columns=PETA_KOLOM)

    cek(df.index.is_monotonic_increasing, "Data terurut naik berdasarkan waktu")
    cek(not df.index.duplicated().any(), "Tidak ada timestamp duplikat tersisa")
    cek(list(df.columns) == ["pm25", "pm10", "co2", "temp", "hum"],
        "Kolom akhir: pm25, pm10, co2, temp, hum")
    print(f"   Baris setelah cleaning : {len(df)}")
    return df


def siapkan_data_per_jam(df):
    """Tandai saturasi sensor -> resample per jam -> lengkapi sumbu waktu."""
    df = df.copy()

    mask = pd.Series(False, index=df.index)
    for kolom, batas in BATAS_SATURASI.items():
        if kolom in df.columns:
            mask |= df[kolom] >= batas
    print(f"   Bacaan saturasi sensor : {int(mask.sum())}")
    df.loc[mask, [k for k in BATAS_SATURASI if k in df.columns]] = np.nan

    per_jam = df.resample("h").mean()
    grid = pd.date_range(per_jam.index.min().floor("h"),
                         per_jam.index.max().floor("h"), freq="h")
    per_jam = per_jam.reindex(grid)

    n_awal = int(per_jam["pm25"].isna().sum())
    per_jam = per_jam.interpolate(method="time", limit=MAKS_JAM_INTERPOLASI,
                                  limit_area="inside")
    n_akhir = int(per_jam["pm25"].isna().sum())
    print(f"   Jam kosong : {n_awal} -> {n_akhir} (interpolasi <= {MAKS_JAM_INTERPOLASI} jam)")

    cek(len(per_jam) == len(grid), f"Sumbu waktu kontinu ({len(grid)} jam)")
    cek(per_jam.index.to_series().diff().dropna().dt.total_seconds().eq(3600).all(),
        "Jarak antar baris tepat 1 jam")
    return per_jam


# ============================================================================
# TAHAP 4 : FEATURE ENGINEERING HARIAN
# ============================================================================
def buat_fitur_harian(per_jam):
    """
    1 baris = 1 hari. Hanya hari dengan 24 jam lengkap yang dipakai
    (supaya semua fitur dihitung dari jumlah observasi yang sama).
    """
    per_jam = per_jam.copy()
    per_jam["tanggal"] = per_jam.index.date
    per_jam["jam"] = per_jam.index.hour

    g = per_jam.groupby("tanggal")
    harian = pd.DataFrame({
        "pm25_mean": g["pm25"].mean(),
        "pm10_mean": g["pm10"].mean(),
        "pm10_max": g["pm10"].max(),
        "pm10_std": g["pm10"].std(),
        "co2_mean": g["co2"].mean(),
        "co2_max": g["co2"].max(),
        "temp_mean": g["temp"].mean(),
        "temp_max": g["temp"].max(),
        "hum_mean": g["hum"].mean(),
        "hum_min": g["hum"].min(),
        "n_jam": g["pm25"].count(),
    })
    harian.index = pd.to_datetime(harian.index)
    harian.index.name = "tanggal"

    # --- fitur pola per bagian hari (berbasis PM10, bukan PM2.5) ---
    per_jam["periode"] = pd.cut(per_jam["jam"], bins=[-1, 4, 10, 15, 19, 23],
                                labels=["malam", "pagi", "siang", "sore", "malam2"])
    per_jam["periode"] = per_jam["periode"].astype(str).replace("malam2", "malam")
    pola = (per_jam.groupby(["tanggal", "periode"])["pm10"].mean()
            .unstack("periode"))
    pola.index = pd.to_datetime(pola.index)
    for p in PERIODE:
        harian[f"pm10_{p}"] = pola.get(p)

    # --- jam puncak PM10 (per hari) ---
    piv_jam = per_jam.groupby(["tanggal", "jam"])["pm10"].mean().unstack("jam")
    piv_jam.index = pd.to_datetime(piv_jam.index)
    piv_jam = piv_jam.dropna(how="all")          # hari tanpa PM10 sama sekali
    harian["jam_puncak_pm10"] = piv_jam.idxmax(axis=1).reindex(harian.index)

    # --- rentang PM10 harian dan fitur waktu ---
    pm10_min = per_jam.groupby("tanggal")["pm10"].min()
    pm10_min.index = pd.to_datetime(pm10_min.index)
    harian["pm10_range"] = harian["pm10_max"] - pm10_min.reindex(harian.index)

    harian["bulan"] = harian.index.month
    harian["hari"] = harian.index.day_of_week
    harian["akhir_pekan"] = (harian["hari"] >= 5).astype(int)

    n_total = len(harian)
    harian = harian[harian["n_jam"] == 24].drop(columns="n_jam")

    print(f"   Hari dalam rentang   : {n_total}")
    print(f"   Hari lengkap (24 jam): {len(harian)}")
    cek(harian.isna().sum().sum() == 0, "Matriks fitur bebas nilai kosong")
    cek(set(FITUR_LENGKAP).issubset(harian.columns),
        f"Semua {len(FITUR_LENGKAP)} fitur berhasil dibuat")
    return harian


# ============================================================================
# TAHAP 5 : PEMBENTUKAN LABEL
# ============================================================================
def buat_label(harian):
    """
    Label = kategori PM2.5 harian memakai ambang WHO 2021.
    Ini label BERBASIS DOMAIN (regulasi), bukan hasil clustering,
    sehingga evaluasi tidak melingkar.
    """
    label = pd.cut(harian["pm25_mean"], bins=AMBANG_LABEL,
                   labels=NAMA_LABEL, include_lowest=True)

    print("   Ambang label (WHO 2021, PM2.5 24 jam):")
    print(f"      <= 25      -> Baik")
    print(f"      25 - 37.5  -> Sedang")
    print(f"      37.5 - 50  -> Buruk")
    print(f"      > 50       -> Sangat Buruk")
    print()
    dist = label.value_counts().reindex(NAMA_LABEL)
    for nama, jml in dist.items():
        print(f"   {nama:14s}: {jml:3d} hari ({jml / len(label) * 100:5.1f}%)")

    cek(label.notna().all(), "Semua hari mendapat label")
    cek(dist.min() >= 10,
        f"Setiap kelas punya minimal 10 anggota (terkecil {int(dist.min())})")
    cek(dist.max() / dist.min() < 5,
        f"Rasio kelas terbesar/terkecil = {dist.max() / dist.min():.1f} (< 5, cukup seimbang)")
    return label


# ============================================================================
# TAHAP 6 : PEMISAHAN DATA
# ============================================================================
def pisahkan_data(X, y, rasio_uji=0.2):
    """
    Dua skema pembagian:

    1) STRATIFIED RANDOM (dipakai sebagai evaluasi utama)
       Proporsi kelas di train dan test dijaga sama. Cocok untuk menilai
       kemampuan model secara umum.

    2) KRONOLOGIS (dipakai sebagai uji ketahanan)
       Train = 80% data paling awal, test = 20% paling akhir.
       Lebih ketat, karena model harus menghadapi periode yang belum pernah
       dilihat dan tidak boleh "mengintip" masa depan.
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=rasio_uji, stratify=y, random_state=RANDOM_STATE
    )

    n = len(X)
    batas = int(n * (1 - rasio_uji))
    X_tr_k, X_te_k = X.iloc[:batas], X.iloc[batas:]
    y_tr_k, y_te_k = y.iloc[:batas], y.iloc[batas:]

    print(f"   Total data   : {n} hari")
    print(f"   Stratified   : train {len(X_tr)} | test {len(X_te)}")
    print(f"   Kronologis   : train {len(X_tr_k)} ({X.index[0].date()} s/d "
          f"{X.index[batas - 1].date()}) | test {len(X_te_k)} "
          f"({X.index[batas].date()} s/d {X.index[-1].date()})")

    cek(len(X_tr) + len(X_te) == n, "Jumlah data train + test = total")
    cek(X_tr.index.intersection(X_te.index).empty,
        "Tidak ada tanggal yang muncul di train dan test (tidak bocor)")
    cek(X_tr_k.index.max() < X_te_k.index.min(),
        "Split kronologis benar: seluruh train lebih awal dari test")
    return (X_tr, X_te, y_tr, y_te), (X_tr_k, X_te_k, y_tr_k, y_te_k)


# ============================================================================
# TAHAP 7 : TUNING HYPERPARAMETER
# ============================================================================
def tuning(X_tr, y_tr):
    """
    GridSearchCV dengan StratifiedKFold(5).

    Kenapa f1_macro sebagai skor utama?
    Karena kelasnya tidak persis sama besar (29 vs 66). Akurasi saja bisa
    menipu: model yang selalu menebak kelas mayoritas sudah dapat ~30%.
    f1_macro memberi bobot sama untuk setiap kelas, sehingga kelas kecil
    tetap diperhitungkan.

    Parameter yang dicari:
      - criterion        : gini / entropy
      - max_depth        : kedalaman maksimum (kontrol overfitting)
      - min_samples_leaf : minimal sampel di daun (kontrol overfitting)
      - class_weight     : None / balanced
    """
    grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 3, 4, 5, 6, 8, None],
        "min_samples_leaf": [1, 3, 5, 10],
        "class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pencarian = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
    )
    pencarian.fit(X_tr, y_tr)

    hasil = pd.DataFrame(pencarian.cv_results_)
    kolom = ["param_criterion", "param_max_depth", "param_min_samples_leaf",
             "param_class_weight", "mean_test_score", "std_test_score",
             "mean_train_score", "rank_test_score"]
    hasil = hasil[kolom].sort_values("rank_test_score")
    hasil["param_max_depth"] = hasil["param_max_depth"].fillna("None")
    hasil["param_class_weight"] = hasil["param_class_weight"].fillna("None")

    print(f"   Kombinasi diuji : {len(hasil)}")
    print(f"   Parameter terbaik : {pencarian.best_params_}")
    print(f"   F1-macro CV terbaik : {pencarian.best_score_:.4f}")
    print()
    print(hasil.head(5).to_string(index=False).replace("\n", "\n   "))

    cek(pencarian.best_score_ > 0, "Skor CV positif (model belajar sesuatu)")
    cek(pencarian.best_estimator_ is not None, "Model terbaik berhasil dilatih")
    return pencarian, hasil


# ============================================================================
# TAHAP 7b : PEMANGKASAN POHON (COST-COMPLEXITY PRUNING)
# ============================================================================
def pangkas_pohon(X_tr, y_tr, params, n_alpha=40):
    """
    Post-pruning dengan ccp_alpha (Minimal Cost-Complexity Pruning).

    Kenapa perlu dipangkas?
    Grid search di atas bisa memilih pohon yang tumbuh sampai daun murni
    (max_depth=None, min_samples_leaf=1). Pohon seperti itu punya skor
    latih 1.000 tetapi skor uji jauh lebih rendah -> overfitting. Ia juga
    menghafal noise: cabang seperti "hari <= 3.50" tidak punya makna fisik.

    Ide pruning: setiap subpohon T diberi biaya

        R_alpha(T) = R(T) + alpha * |T|

    R(T)   = jumlah error (impurity) pada daun-daun T
    |T|    = jumlah daun (ukuran pohon)
    alpha  = "harga" satu daun tambahan

    Semakin besar alpha, semakin mahal pohon besar, sehingga pohon makin
    dipangkas. scikit-learn menyediakan seluruh jalur nilai alpha kritis
    lewat cost_complexity_pruning_path(); kita uji tiap kandidat alpha
    dengan cross-validation dan memilih yang terbaik.

    Aturan pemilihan: 1-SE rule (one standard error) + syarat cakupan kelas.
    Di antara alpha yang skor CV-nya masih dalam 1 standar deviasi dari
    skor terbaik, dipilih alpha TERBESAR (pohon paling sederhana). Tujuannya
    memilih model paling ringkas yang performanya secara statistik tidak
    bisa dibedakan dari yang terbaik -> lebih tahan generalisasi.

    Syarat tambahan: pohon hasil pangkas WAJIB masih bisa memprediksi
    keempat kelas. Tanpa syarat ini, 1-SE rule bisa memangkas terlalu jauh
    sampai satu kelas hilang dari daun (mis. "Baik" tidak pernah bisa
    dihasilkan) -- model jadi tidak lengkap meski skor agregatnya terlihat
    wajar.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    n_kelas = len(np.unique(y_tr))

    pohon_penuh = DecisionTreeClassifier(random_state=RANDOM_STATE,
                                         **params).fit(X_tr, y_tr)
    jalur = pohon_penuh.cost_complexity_pruning_path(X_tr, y_tr)

    kandidat = np.unique(np.round(jalur.ccp_alphas, 8))
    kandidat = kandidat[kandidat > 0]
    if len(kandidat) > n_alpha:
        kandidat = np.unique(np.quantile(kandidat, np.linspace(0, 1, n_alpha)))

    baris = []
    for a in kandidat:
        m = DecisionTreeClassifier(random_state=RANDOM_STATE, ccp_alpha=a,
                                   **params)
        skor = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="f1_macro")
        m.fit(X_tr, y_tr)
        baris.append({
            "ccp_alpha": float(a),
            "f1_cv": float(skor.mean()),
            "f1_cv_std": float(skor.std()),
            "jumlah_daun": int(m.get_n_leaves()),
            "kedalaman": int(m.get_depth()),
            "jumlah_kelas_terprediksi": int(len(np.unique(m.predict(X_tr)))),
        })
    tabel = pd.DataFrame(baris).sort_values("ccp_alpha").reset_index(drop=True)

    # --- 1-SE rule, dibatasi pada pohon yang masih mencakup semua kelas ---
    layak_kelas = tabel[tabel["jumlah_kelas_terprediksi"] == n_kelas]
    if layak_kelas.empty:                       # jaring pengaman
        layak_kelas = tabel
    i_best = int(layak_kelas["f1_cv"].idxmax())
    ambang = layak_kelas.loc[i_best, "f1_cv"] - layak_kelas.loc[i_best, "f1_cv_std"]
    layak = layak_kelas[layak_kelas["f1_cv"] >= ambang]
    alpha_pilih = float(layak["ccp_alpha"].max())

    model = DecisionTreeClassifier(random_state=RANDOM_STATE,
                                   ccp_alpha=alpha_pilih, **params)
    model.fit(X_tr, y_tr)

    print(f"   Pohon sebelum pangkas : {pohon_penuh.get_n_leaves()} daun, "
          f"kedalaman {pohon_penuh.get_depth()}")
    print(f"   Kandidat alpha diuji  : {len(tabel)}")
    print(f"   alpha skor CV terbaik : {tabel.loc[int(tabel['f1_cv'].idxmax()), 'ccp_alpha']:.6f} "
          f"(F1 {tabel['f1_cv'].max():.4f})")
    print(f"   alpha terpilih (1-SE) : {alpha_pilih:.6f}")
    print(f"   Pohon sesudah pangkas : {model.get_n_leaves()} daun, "
          f"kedalaman {model.get_depth()}")

    cek(model.get_n_leaves() <= pohon_penuh.get_n_leaves(),
        "Pemangkasan tidak menambah jumlah daun")
    cek(alpha_pilih >= 0, "Nilai ccp_alpha tidak negatif")
    cek(len(np.unique(model.predict(X_tr))) == n_kelas,
        "Pohon hasil pangkas masih dapat memprediksi semua kelas")
    return model, tabel, alpha_pilih


# ============================================================================
# TAHAP 8 : EVALUASI
# ============================================================================
def hitung_metrik(y_true, y_pred, nama_model="Model"):
    """Kumpulkan semua metrik klasifikasi ke dalam satu baris."""
    return {
        "model": nama_model,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro",
                                           zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro",
                                     zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted",
                                zero_division=0),
    }


def evaluasi_model(model, X_te, y_te, X_tr, y_tr, nama="Decision Tree"):
    y_pred = model.predict(X_te)
    metrik = hitung_metrik(y_te, y_pred, nama)

    # baseline: selalu menebak kelas terbanyak
    baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    akurasi_baseline = accuracy_score(y_te, baseline.predict(X_te))

    print(f"   Akurasi            : {metrik['accuracy']:.4f}")
    print(f"   Balanced accuracy  : {metrik['balanced_accuracy']:.4f}")
    print(f"   Precision (macro)  : {metrik['precision_macro']:.4f}")
    print(f"   Recall (macro)     : {metrik['recall_macro']:.4f}")
    print(f"   F1 (macro)         : {metrik['f1_macro']:.4f}")
    print(f"   F1 (weighted)      : {metrik['f1_weighted']:.4f}")
    print(f"   Baseline (kelas mayoritas) : {akurasi_baseline:.4f}")
    print(f"   Selisih vs baseline        : "
          f"{(metrik['accuracy'] - akurasi_baseline) * 100:+.1f} poin")

    print("\n   Laporan per kelas:")
    laporan = classification_report(y_te, y_pred, zero_division=0,
                                    output_dict=True, digits=3)
    print(classification_report(y_te, y_pred, zero_division=0, digits=3)
          .replace("\n", "\n   "))

    cek(metrik["accuracy"] > akurasi_baseline,
        f"Akurasi ({metrik['accuracy']:.3f}) mengalahkan baseline "
        f"({akurasi_baseline:.3f})")
    cek(len(np.unique(y_pred)) >= 2, "Model memprediksi lebih dari satu kelas")
    return metrik, pd.DataFrame(laporan).T, y_pred


# ============================================================================
# TAHAP 9 : ABLASI & PERBANDINGAN
# ============================================================================
def ablasi_fitur(X, y, split, model_params):
    """
    Uji kontribusi PM10: latih model yang sama tanpa fitur PM10.
    Kalau akurasi jatuh drastis, berarti PM10 adalah sinyal utama.
    """
    X_tr, X_te, y_tr, y_te = split
    baris = []

    for nama, kolom in [("Semua fitur", FITUR_LENGKAP),
                        ("Tanpa PM10", FITUR_TANPA_PM10)]:
        m = DecisionTreeClassifier(random_state=RANDOM_STATE,
                                   **model_params).fit(X_tr[kolom], y_tr)
        pred = m.predict(X_te[kolom])
        met = hitung_metrik(y_te, pred, nama)
        met["jumlah_fitur"] = len(kolom)
        baris.append(met)

    hasil = pd.DataFrame(baris)
    print(hasil[["model", "jumlah_fitur", "accuracy", "f1_macro"]]
          .round(4).to_string(index=False).replace("\n", "\n   "))
    return hasil


def bandingkan_model(X, y, split, model_params):
    """Bandingkan Decision Tree dengan baseline dan model lain."""
    X_tr, X_te, y_tr, y_te = split
    kandidat = {
        "Baseline (mayoritas)": DummyClassifier(strategy="most_frequent"),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE,
                                                **model_params),
        "Random Forest": RandomForestClassifier(n_estimators=300,
                                                random_state=RANDOM_STATE),
        "K-NN (k=7, diskalakan)": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=7)),
        ]),
    }
    baris = []
    for nama, model in kandidat.items():
        model.fit(X_tr, y_tr)
        baris.append(hitung_metrik(y_te, model.predict(X_te), nama))
    hasil = pd.DataFrame(baris)
    print(hasil[["model", "accuracy", "balanced_accuracy", "f1_macro"]]
          .round(4).to_string(index=False).replace("\n", "\n   "))
    return hasil


# ============================================================================
# TAHAP 10 : VISUALISASI
# ============================================================================
def plot_distribusi_kelas(harian, label, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # kiri: histogram PM2.5 dengan garis ambang
    axes[0].hist(harian["pm25_mean"], bins=30, color="tab:blue", alpha=0.75)
    for amb in AMBANG_LABEL[1:-1]:
        axes[0].axvline(amb, color="red", ls="--", lw=1.2)
        axes[0].text(amb, axes[0].get_ylim()[1] * 0.9, f" {amb:g}",
                     color="red", fontsize=8)
    axes[0].set_xlabel("PM2.5 harian (µg/m³)")
    axes[0].set_ylabel("Jumlah hari")
    axes[0].set_title("Sebaran PM2.5 harian + ambang WHO 2021")

    # kanan: jumlah per kelas
    dist = label.value_counts().reindex(NAMA_LABEL)
    warna = sns.color_palette("RdYlGn_r", n_colors=len(NAMA_LABEL))
    bars = axes[1].bar(dist.index, dist.values, color=warna)
    for b, v in zip(bars, dist.values):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1, str(v),
                     ha="center", fontsize=9)
    axes[1].set_ylabel("Jumlah hari")
    axes[1].set_title("Keseimbangan kelas target")
    axes[1].tick_params(axis="x", rotation=10)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_te, y_pred, path):
    cm = confusion_matrix(y_te, y_pred, labels=NAMA_LABEL)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, data, judul, fmt in [
        (axes[0], cm, "Jumlah hari", "d"),
        (axes[1], cm_norm, "Proporsi per kelas sebenarnya", ".2f"),
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", cbar=False,
                    xticklabels=NAMA_LABEL, yticklabels=NAMA_LABEL, ax=ax,
                    annot_kws={"size": 11})
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(judul)
    fig.suptitle("Confusion Matrix — Decision Tree (data uji)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return cm


def plot_pohon(model, path, kedalaman=3):
    """Gambar pohon. Dibatasi 3 level supaya tetap terbaca."""
    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(
        model, ax=ax,
        feature_names=model.feature_names_in_,
        class_names=model.classes_,
        filled=True, rounded=True, proportion=True,
        max_depth=kedalaman, fontsize=9, impurity=True,
    )
    ax.set_title(
        f"Pohon Keputusan (ditampilkan maksimal {kedalaman} level)\n"
        f"accuracy=warna, gini=kemurnian node, value=proporsi kelas"
    )
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_importance(model, path):
    imp = pd.Series(model.feature_importances_, index=model.feature_names_in_)
    imp = imp.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    warna = ["tab:grey" if v == 0 else "tab:blue" for v in imp.values]
    ax.barh(imp.index, imp.values, color=warna)
    for i, v in enumerate(imp.values):
        if v > 0.005:
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Tingkat kepentingan (Gini importance)")
    ax.set_title("Kontribusi tiap fitur")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return imp


def plot_tuning(hasil_grid, path):
    """Kurva skor CV terhadap max_depth dan min_samples_leaf."""
    df = hasil_grid.copy()
    # rata-ratakan seluruh kombinasi parameter lain pada tiap nilai x
    dalam = df.groupby("param_max_depth", as_index=False)["mean_test_score"].mean()
    daun = df.groupby("param_min_samples_leaf", as_index=False)["mean_test_score"].mean()
    dalam["max_depth_str"] = dalam["param_max_depth"].astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    axes[0].plot(dalam["max_depth_str"], dalam["mean_test_score"],
                 marker="o", color="tab:blue")
    axes[0].set_xlabel("max_depth (None = tanpa batas)")
    axes[0].set_ylabel("F1-macro (CV, rata-rata)")
    axes[0].set_title("Pengaruh kedalaman pohon")

    axes[1].plot(daun["param_min_samples_leaf"], daun["mean_test_score"],
                 marker="o", color="tab:green")
    axes[1].set_xlabel("min_samples_leaf")
    axes[1].set_ylabel("F1-macro (CV, rata-rata)")
    axes[1].set_title("Pengaruh minimal sampel per daun")

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_perbandingan(df, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    data = df.melt(id_vars="model",
                   value_vars=["accuracy", "f1_macro"],
                   var_name="metrik", value_name="nilai")
    sns.barplot(data=data, x="model", y="nilai", hue="metrik", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan model pada data uji")
    ax.tick_params(axis="x", rotation=12)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7, padding=2)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pemangkasan(tabel, alpha_pilih, path):
    """
    Kurva pemangkasan: skor CV dan jumlah daun sebagai fungsi ccp_alpha.
    Sumbu x logaritmik karena alpha membentang beberapa orde besaran.
    """
    df = tabel[tabel["ccp_alpha"] > 0].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    axes[0].plot(df["ccp_alpha"], df["f1_cv"], marker=".", color="tab:blue",
                 label="F1-macro CV")
    axes[0].fill_between(df["ccp_alpha"],
                         df["f1_cv"] - df["f1_cv_std"],
                         df["f1_cv"] + df["f1_cv_std"],
                         alpha=0.18, color="tab:blue", label="± 1 std")
    axes[0].axvline(alpha_pilih, color="tab:red", ls="--", lw=1.6,
                    label=f"alpha terpilih = {alpha_pilih:.4g}")
    axes[0].set_xscale("symlog", linthresh=1e-4)
    axes[0].set_xlabel("ccp_alpha (harga satu daun tambahan)")
    axes[0].set_ylabel("F1-macro (CV)")
    axes[0].set_title("Pemilihan kekuatan pemangkasan")
    axes[0].legend(fontsize=8)

    axes[1].plot(df["ccp_alpha"], df["jumlah_daun"], marker=".",
                 color="tab:purple", label="jumlah daun")
    axes[1].axvline(alpha_pilih, color="tab:red", ls="--", lw=1.6)
    axes[1].set_xscale("symlog", linthresh=1e-4)
    axes[1].set_xlabel("ccp_alpha")
    axes[1].set_ylabel("Jumlah daun")
    axes[1].set_title("Ukuran pohon vs kekuatan pemangkasan")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_uji_kronologis(y_te_k, y_pred_k, path):
    """Bandingkan aktual vs prediksi sepanjang waktu (split kronologis)."""
    kode = {nama: i for i, nama in enumerate(NAMA_LABEL)}
    aktual = [kode[v] for v in y_te_k]
    prediksi = [kode[v] for v in y_pred_k]

    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.step(y_te_k.index, aktual, where="mid", color="black", lw=2,
            label="Aktual")
    ax.scatter(y_te_k.index, prediksi, s=28, color="tab:red", alpha=0.75,
               label="Prediksi")
    ax.set_yticks(range(len(NAMA_LABEL)))
    ax.set_yticklabels(NAMA_LABEL)
    ax.set_ylabel("Kategori")
    ax.set_title("Uji kronologis: aktual vs prediksi (periode uji = 20% terakhir)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description="Decision tree kualitas udara Benowo")
    ap.add_argument("--input", "-i", default=None)
    ap.add_argument("--output", "-o", default="hasil_decision_tree_benowo")
    ap.add_argument("--tanpa-pm10", action="store_true",
                    help="Latih model hanya dengan fitur non-PM10")
    ap.add_argument("--show", action="store_true")
    args, _ = ap.parse_known_args(argv)

    os.makedirs(args.output, exist_ok=True)
    path_csv = cari_file_input(args.input)
    out = args.output

    def p(nama):
        return os.path.join(out, nama)

    # ---------------- 1 ----------------
    tahap(1, "LOAD DATA MENTAH")
    df_mentah = load_data(path_csv)

    # ---------------- 2 ----------------
    tahap(2, "CLEANING DASAR")
    df = bersihkan_dasar(df_mentah)

    # ---------------- 3 ----------------
    tahap(3, "SATURASI SENSOR, GAP WAKTU, RESAMPLING PER JAM")
    per_jam = siapkan_data_per_jam(df)

    # ---------------- 4 ----------------
    tahap(4, "FEATURE ENGINEERING HARIAN")
    harian = buat_fitur_harian(per_jam)
    print(f"   Jumlah fitur : {len(FITUR_LENGKAP)}")
    print(f"      PM10 ({len(FITUR_PM10)}) : {FITUR_PM10}")
    print(f"      lain ({len(FITUR_LAIN)}) : {FITUR_LAIN}")
    print(f"      waktu ({len(FITUR_WAKTU)}) : {FITUR_WAKTU}")

    # ---------------- 5 ----------------
    tahap(5, "PEMBENTUKAN LABEL (WHO 2021)")
    label = buat_label(harian)

    # ---------------- 6 ----------------
    tahap(6, "PEMISAHAN DATA LATIH / UJI")
    fitur_dipakai = FITUR_TANPA_PM10 if args.tanpa_pm10 else FITUR_LENGKAP
    X = harian[fitur_dipakai].copy()
    y = label.copy()
    split, split_k = pisahkan_data(X, y)
    print(f"   Fitur dipakai : {len(fitur_dipakai)}")

    # ---------------- 7 ----------------
    tahap(7, "TUNING HYPERPARAMETER (GridSearchCV)")
    X_tr, X_te, y_tr, y_te = split
    pencarian, hasil_grid = tuning(X_tr, y_tr)
    hasil_grid.to_csv(p("hasil_tuning.csv"), index=False)

    tahap("7b", "PEMANGKASAN POHON (COST-COMPLEXITY PRUNING)")
    params = dict(pencarian.best_params_)
    model, tabel_pangkas, alpha_pilih = pangkas_pohon(X_tr, y_tr, params)
    tabel_pangkas.to_csv(p("hasil_pemangkasan.csv"), index=False)

    # ---------------- 8 ----------------
    tahap(8, "EVALUASI PADA DATA UJI")
    metrik, laporan, y_pred = evaluasi_model(model, X_te, y_te, X_tr, y_tr)
    pd.DataFrame([metrik]).to_csv(p("metrik_test.csv"), index=False)
    laporan.to_csv(p("classification_report.csv"))
    cm = plot_confusion(y_te, y_pred, p("02_confusion_matrix.png"))
    pd.DataFrame(cm, index=NAMA_LABEL, columns=NAMA_LABEL).to_csv(
        p("confusion_matrix.csv"))

    prediksi = pd.DataFrame({
        "tanggal": y_te.index,
        "aktual": y_te.values,
        "prediksi": y_pred,
    })
    prediksi["benar"] = prediksi["aktual"] == prediksi["prediksi"]
    prediksi.to_csv(p("prediksi_test.csv"), index=False)

    # ---------------- 9 ----------------
    tahap(9, "ABLASI FITUR DAN PERBANDINGAN MODEL")
    params["ccp_alpha"] = alpha_pilih
    print("   Parameter model final:", params)
    print("\n   Ablasi (kontribusi PM10):")
    df_ablasi = ablasi_fitur(X, y, split, params)
    df_ablasi.to_csv(p("ablation.csv"), index=False)

    print("\n   Perbandingan model:")
    df_banding = bandingkan_model(X, y, split, params)
    df_banding.to_csv(p("perbandingan_model.csv"), index=False)

    print("\n   Uji ketahanan (split kronologis, 20% data terakhir):")
    X_tr_k, X_te_k, y_tr_k, y_te_k = split_k
    model_k = DecisionTreeClassifier(random_state=RANDOM_STATE,
                                     **params).fit(X_tr_k, y_tr_k)
    y_pred_k = model_k.predict(X_te_k)
    metrik_k = hitung_metrik(y_te_k, y_pred_k, "Kronologis")
    for k, v in metrik_k.items():
        if k != "model":
            print(f"   {k:20s}: {v:.4f}")
    pd.DataFrame([metrik_k]).to_csv(p("metrik_kronologis.csv"), index=False)

    # ---------------- 10 ----------------
    tahap(10, "VISUALISASI & PENYIMPANAN")

    plot_distribusi_kelas(harian, label, p("01_distribusi_kelas.png"))
    plot_pohon(model, p("03_pohon_keputusan.png"), kedalaman=4)
    imp = plot_importance(model, p("04_feature_importance.png"))
    plot_tuning(hasil_grid, p("05_kurva_tuning.png"))
    plot_perbandingan(df_banding, p("06_perbandingan_model.png"))
    plot_uji_kronologis(y_te_k, y_pred_k, p("07_uji_kronologis.png"))
    plot_pemangkasan(tabel_pangkas, alpha_pilih,
                     p("08_kurva_pemangkasan.png"))

    # tabel fitur + label
    data_model = harian[fitur_dipakai].copy()
    data_model.insert(0, "kategori_pm25", label.values)
    data_model.insert(1, "pm25_mean", harian["pm25_mean"].values)
    data_model.to_csv(p("data_model.csv"))

    # aturan pohon dalam bentuk teks
    aturan = export_text(model, feature_names=list(model.feature_names_in_),
                         decimals=2)
    with open(p("aturan_pohon.txt"), "w", encoding="utf-8") as f:
        f.write(aturan)

    print("\n   Aturan pohon (bentuk teks):")
    for baris in aturan.splitlines()[:25]:
        print(f"   {baris}")
    print("   ... (lengkap di aturan_pohon.txt)")

    print(f"\n   Fitur paling berpengaruh:")
    for nama, nilai in imp.sort_values(ascending=False).head(5).items():
        print(f"      {nama:18s}: {nilai:.3f}")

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

    print("\n[SELESAI] Pipeline decision tree berjalan tanpa error.")
    return model, metrik, df_banding


if __name__ == "__main__":
    main()
