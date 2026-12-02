"""
Analisis Fitur + Lanjutan Decision Tree — Kualitas Udara Benowo
================================================================

Melanjutkan `decision_tree_benowo.py`. Preprocessing & feature engineering
diambil langsung dari skrip itu (import), jadi fitur dan label identik.

Bagian A — Analisis fitur (18 fitur harian)
   A1. Statistik deskriptif tiap fitur
   A2. Rata-rata fitur per kelas WHO (profil kelas)
   A3. Daya pembeda univariat: Spearman vs pm25_mean, Kruskal-Wallis,
       Mutual Information
   A4. Kepentingan fitur menurut model: pohon final (dipangkas), pohon penuh,
       Random Forest (Gini) dan permutation importance
   A5. Redundansi antar fitur (korelasi Spearman antar fitur)

Bagian B — Lanjutan: Decision Tree untuk PREDIKSI BESOK (H+1)
   Fitur hari ini (t) -> kategori PM2.5 besok (t+1).
   Dibandingkan dengan baseline persistence ("besok = hari ini").
   Dievaluasi dengan split kronologis (latih masa lalu, uji masa depan).

Jalankan:
   python analisis_fitur_benowo.py
Output: hasil_decision_tree_benowo/fitur/
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier, export_text

import decision_tree_benowo as dt

warnings.filterwarnings("ignore")
OUT = os.path.join("hasil_decision_tree_benowo", "fitur")
RS = dt.RANDOM_STATE

# parameter model final dari decision_tree_benowo.py (hasil tuning + pruning)
PARAM_FINAL = dict(criterion="entropy", max_depth=None, min_samples_leaf=1,
                   class_weight=None, ccp_alpha=0.129117)

KELOMPOK = {f: "PM10" for f in dt.FITUR_PM10}
KELOMPOK.update({f: "Cuaca/CO2" for f in dt.FITUR_LAIN})
KELOMPOK["jam_puncak_pm10"] = "PM10"
KELOMPOK.update({f: "Waktu" for f in dt.FITUR_WAKTU})


def siapkan():
    df = dt.bersihkan_dasar(dt.load_data(dt.cari_file_input(None)))
    harian = dt.buat_fitur_harian(dt.siapkan_data_per_jam(df))
    label = dt.buat_label(harian)
    return harian, label


# ============================================================================
# BAGIAN A
# ============================================================================
def analisis_fitur(harian, label):
    X = harian[dt.FITUR_LENGKAP]
    y = label

    # A1 statistik deskriptif
    desk = X.describe().T[["mean", "std", "min", "50%", "max"]]
    desk.insert(0, "kelompok", [KELOMPOK[f] for f in desk.index])
    desk.round(3).to_csv(os.path.join(OUT, "A1_statistik_fitur.csv"))

    # A2 profil kelas
    profil = X.groupby(y, observed=True).mean().T[dt.NAMA_LABEL]
    profil.round(2).to_csv(os.path.join(OUT, "A2_rata2_fitur_per_kelas.csv"))

    # A3 daya pembeda univariat
    mi = mutual_info_classif(X, y, discrete_features=[f in ("bulan", "hari",
                             "akhir_pekan", "jam_puncak_pm10") for f in X],
                             random_state=RS)
    baris = []
    for i, f in enumerate(X.columns):
        rho, p_rho = spearmanr(X[f], harian["pm25_mean"])
        grup = [X.loc[y == k, f] for k in dt.NAMA_LABEL]
        h, p_h = kruskal(*grup) if X[f].nunique() > 1 else (np.nan, np.nan)
        baris.append(dict(fitur=f, kelompok=KELOMPOK[f],
                          spearman_vs_pm25=rho, p_spearman=p_rho,
                          kruskal_H=h, p_kruskal=p_h, mutual_info=mi[i]))
    uni = pd.DataFrame(baris).sort_values("mutual_info", ascending=False)
    uni.round(4).to_csv(os.path.join(OUT, "A3_daya_pembeda_univariat.csv"),
                        index=False)

    # A4 kepentingan fitur menurut model (split stratified yang sama)
    (X_tr, X_te, y_tr, y_te), _ = dt.pisahkan_data(X, y)
    pohon_final = DecisionTreeClassifier(random_state=RS, **PARAM_FINAL).fit(X_tr, y_tr)
    pohon_penuh = DecisionTreeClassifier(random_state=RS, criterion="entropy").fit(X_tr, y_tr)
    rf = RandomForestClassifier(n_estimators=500, random_state=RS, n_jobs=-1).fit(X_tr, y_tr)
    perm = permutation_importance(rf, X_te, y_te, n_repeats=30,
                                  random_state=RS, scoring="f1_macro")
    imp = pd.DataFrame({
        "kelompok": [KELOMPOK[f] for f in X.columns],
        "pohon_final": pohon_final.feature_importances_,
        "pohon_penuh": pohon_penuh.feature_importances_,
        "random_forest": rf.feature_importances_,
        "permutation_rf": perm.importances_mean,
        "permutation_rf_std": perm.importances_std,
    }, index=X.columns).sort_values("random_forest", ascending=False)
    imp.round(4).to_csv(os.path.join(OUT, "A4_kepentingan_fitur_model.csv"))

    # A5 redundansi
    kor = X.corr(method="spearman")
    kor.round(3).to_csv(os.path.join(OUT, "A5_korelasi_antar_fitur.csv"))

    # --- grafik ---
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(kor, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True,
                fmt=".2f", annot_kws={"size": 6}, ax=ax)
    ax.set_title("Korelasi Spearman antar fitur harian")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "A5_korelasi_antar_fitur.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
    urut = imp.index[::-1]
    for ax, kol, judul in zip(axes, ["pohon_penuh", "random_forest", "permutation_rf"],
                              ["Pohon penuh (Gini/Entropy)", "Random Forest (Gini)",
                               "Permutation importance RF (F1-macro)"]):
        ax.barh(urut, imp.loc[urut, kol], color=[
            {"PM10": "tab:blue", "Cuaca/CO2": "tab:orange", "Waktu": "tab:green"}[KELOMPOK[f]]
            for f in urut])
        ax.set_title(judul); ax.axvline(0, color="k", lw=0.5)
    fig.suptitle("Kepentingan fitur (biru = PM10, oranye = cuaca/CO2, hijau = waktu)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "A4_kepentingan_fitur.png"), dpi=150)
    plt.close(fig)

    top = ["pm10_mean", "pm10_pagi", "co2_mean", "temp_mean", "hum_mean", "bulan"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    d = X.assign(kategori=pd.Categorical(y, categories=dt.NAMA_LABEL, ordered=True))
    for ax, f in zip(axes.ravel(), top):
        sns.boxplot(data=d, x="kategori", y=f, ax=ax, palette="RdYlGn_r")
        ax.set_xlabel("")
    fig.suptitle("Sebaran fitur terpilih per kategori WHO")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "A2_boxplot_fitur_per_kelas.png"), dpi=150)
    plt.close(fig)

    return desk, profil, uni, imp


# ============================================================================
# BAGIAN B
# ============================================================================
def prediksi_besok(harian, label):
    """Fitur hari t -> kategori hari t+1 (hanya pasangan hari berurutan)."""
    X = harian[dt.FITUR_LENGKAP].copy()
    X["kategori_hari_ini"] = label.cat.codes.values      # 0=Baik ... 3=Sangat Buruk
    X["pm25_mean_hari_ini"] = harian["pm25_mean"]        # sah: sudah terukur di hari t
    y_besok = label.shift(-1)
    beruntun = (X.index.to_series().shift(-1) - X.index.to_series()).dt.days == 1
    X, y_besok = X[beruntun], y_besok[beruntun].astype(str)
    persist = label[beruntun].astype(str)

    batas = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:batas], X.iloc[batas:]
    y_tr, y_te = y_besok.iloc[:batas], y_besok.iloc[batas:]

    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RS),
        {"criterion": ["gini", "entropy"], "max_depth": [1, 2, 3, 4, 5],
         "min_samples_leaf": [3, 5, 10, 20], "class_weight": [None, "balanced"]},
        cv=TimeSeriesSplit(5), scoring="f1_macro").fit(X_tr, y_tr)
    model = grid.best_estimator_
    pred = model.predict(X_te)

    def met(nama, p):
        return dict(model=nama, accuracy=accuracy_score(y_te, p),
                    f1_macro=f1_score(y_te, p, average="macro"))

    mayoritas = y_tr.mode()[0]
    hasil = pd.DataFrame([
        met("Baseline mayoritas", [mayoritas] * len(y_te)),
        met("Baseline persistence (besok = hari ini)", persist.iloc[batas:]),
        met("Decision Tree H+1", pred),
    ])
    hasil.round(4).to_csv(os.path.join(OUT, "B_prediksi_besok_metrik.csv"), index=False)
    imp = pd.Series(model.feature_importances_, index=X.columns)
    imp[imp > 0].sort_values(ascending=False).round(4).to_csv(
        os.path.join(OUT, "B_prediksi_besok_fitur.csv"), header=["importance"])
    with open(os.path.join(OUT, "B_prediksi_besok_aturan.txt"), "w") as f:
        f.write(f"Parameter terbaik: {grid.best_params_}\n\n")
        f.write(export_text(model, feature_names=list(X.columns), decimals=2))
    info = dict(n_pasangan=len(X), n_latih=len(X_tr), n_uji=len(X_te),
                periode_uji=f"{X_te.index[0].date()} s/d {X_te.index[-1].date()}",
                param=grid.best_params_)
    return hasil, imp, info


def main():
    os.makedirs(OUT, exist_ok=True)
    harian, label = siapkan()
    print("\n=== BAGIAN A: ANALISIS FITUR ===")
    desk, profil, uni, imp = analisis_fitur(harian, label)
    pd.set_option("display.width", 200)
    print(desk.round(2)); print(profil.round(1)); print(uni.round(3)); print(imp.round(3))
    print("\n=== BAGIAN B: PREDIKSI KATEGORI BESOK ===")
    hasil, imp_b, info = prediksi_besok(harian, label)
    print(info); print(hasil.round(3)); print(imp_b[imp_b > 0].round(3))
    print(open(os.path.join(OUT, "B_prediksi_besok_aturan.txt")).read())
    print(f"\nOutput tersimpan di {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
