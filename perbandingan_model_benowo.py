"""
Perbandingan Tiga Model Data Mining — Kualitas Udara Benowo 2025
=================================================================

Menggabungkan pekerjaan tim:
  (1) K-Means langsung            : clustering 223 profil harian PM2.5 (24 jam)
  (2) Isolation Forest + K-Means  : pisahkan hari anomali dulu, lalu cluster
                                    hari normal  (replikasi pekerjaan rekan tim,
                                    lihat Penjelasan_Proyek_Udara_Benowo.pdf)
  (3) Decision Tree               : klasifikasi kategori PM2.5 harian WHO 2021
                                    (pipeline decision_tree_benowo.py)

Ketiganya dijalankan pada DATA YANG SAMA (preprocessing terpadu, 223 hari), lalu
dibandingkan pada sumbu yang sama:
  A. Kualitas pengelompokan pada ruang profil 24 jam (Silhouette, DBI, CH)
  B. Stabilitas (ARI bootstrap: 10 x sampel acak 90%)
  C. Kesesuaian dengan kategori WHO (ARI, NMI, purity/akurasi)
  D. Metrik khas masing-masing (metrik klasifikasi untuk Decision Tree)

Preprocessing terpadu (disamakan dengan rekan tim supaya angka laporan konsisten):
  - 3 timestamp duplikat dibuang
  - PM2.5 >= 1000 µg/m³ atau PM10 >= 2000 µg/m³ -> NaN
      (88 bacaan saturasi persis 1798/2000 + 10 bacaan transisi 1205–1260 µg/m³
       tepat sebelum/sesudah sensor tertahan di 1798 = 98 bacaan; semuanya pada
       10, 11, 13, 23, 25, 26, 27 Juli 2025)
  - resample per jam, interpolasi linear untuk celah <= 3 jam
  - hanya hari dengan 24 jam PM2.5 lengkap -> 223 hari

Jalankan:
    python perbandingan_model_benowo.py
Output: hasil_perbandingan_model/
"""
import json
import os
import warnings

import matplotlib
import matplotlib.dates
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, adjusted_rand_score,
                             calinski_harabasz_score, davies_bouldin_score,
                             f1_score, normalized_mutual_info_score,
                             silhouette_score, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

import decision_tree_benowo as dt

warnings.filterwarnings("ignore")
OUT = "hasil_perbandingan_model"
RS = 42
K = 3
CONTAMINATION = 0.05
N_BOOT, FRAKSI_BOOT = 10, 0.9
FITUR_IF = ["pm25_mean", "pm25_max", "pm25_std", "pm10_mean",
            "co2_mean", "temp_mean", "hum_mean"]
WARNA = {"Bersih": "#3a9bd5", "Sedang": "#d68a1a", "Polusi Tinggi": "#7b3f22",
         "Anomali": "#d4206f"}
JAM = list(range(24))

# --- preprocessing terpadu: sesuaikan konstanta modul decision tree ---
dt.BATAS_SATURASI = {"pm25": 1000, "pm10": 2000, "pm1": 1000}
dt.MAKS_JAM_INTERPOLASI = 3


def p(nama):
    return os.path.join(OUT, nama)


# ============================================================================
# 1. DATA
# ============================================================================
def siapkan_data():
    df = dt.bersihkan_dasar(dt.load_data(dt.cari_file_input(None)))
    per_jam = dt.siapkan_data_per_jam(df)

    j = per_jam.copy()
    j["tanggal"] = pd.to_datetime(j.index.date)
    j["jam"] = j.index.hour
    profil = j.pivot_table(index="tanggal", columns="jam", values="pm25",
                           aggfunc="first", dropna=False).dropna()
    profil.columns = [int(c) for c in profil.columns]

    # 18 fitur decision tree (pipeline decision_tree_benowo.py)
    harian = dt.buat_fitur_harian(per_jam)
    harian = harian.loc[harian.index.isin(profil.index)]
    profil = profil.loc[harian.index]

    # 7 fitur Isolation Forest (rekan tim)
    g = j[j["tanggal"].isin(profil.index)].groupby("tanggal")
    fitur_if = pd.DataFrame({
        "pm25_mean": g["pm25"].mean(), "pm25_max": g["pm25"].max(),
        "pm25_std": g["pm25"].std(), "pm10_mean": g["pm10"].mean(),
        "co2_mean": g["co2"].mean(), "temp_mean": g["temp"].mean(),
        "hum_mean": g["hum"].mean(),
    }).loc[profil.index]

    label = dt.buat_label(harian)
    dt.cek(len(profil) == len(harian) == len(fitur_if),
           f"Ketiga model memakai {len(profil)} hari yang sama")
    return per_jam, profil, harian, fitur_if, label


def beri_nama(profil, labels, nama_urut):
    """Nama cluster diurutkan dari rata-rata PM2.5 terendah ke tertinggi."""
    rata = profil.groupby(labels).mean().mean(axis=1).sort_values()
    peta = {c: nama_urut[i] for i, c in enumerate(rata.index)}
    return pd.Series(labels, index=profil.index).map(peta)


# ============================================================================
# 2. MODEL
# ============================================================================
def model_kmeans_langsung(profil):
    km = KMeans(K, n_init=20, random_state=RS).fit(profil)
    nama = beri_nama(profil, km.labels_, ["Rendah–Sedang", "Tinggi", "Ekstrem"])
    return km, nama


def model_if_kmeans(profil, fitur_if):
    iso = IsolationForest(contamination=CONTAMINATION, random_state=RS).fit(fitur_if)
    anomali = iso.predict(fitur_if) == -1
    skor = -iso.score_samples(fitur_if)          # makin tinggi makin aneh
    normal = profil[~anomali]

    # pemilihan k pada hari normal
    pilih_k = []
    for k in range(2, 8):
        m = KMeans(k, n_init=20, random_state=RS).fit(normal)
        pilih_k.append(dict(k=k, inertia=m.inertia_,
                            silhouette=silhouette_score(normal, m.labels_),
                            davies_bouldin=davies_bouldin_score(normal, m.labels_),
                            calinski_harabasz=calinski_harabasz_score(normal, m.labels_)))
    km = KMeans(K, n_init=20, random_state=RS).fit(normal)
    nama_normal = beri_nama(normal, km.labels_, ["Bersih", "Sedang", "Polusi Tinggi"])
    nama = pd.Series("Anomali", index=profil.index)
    nama.loc[normal.index] = nama_normal
    return iso, km, anomali, skor, nama, pd.DataFrame(pilih_k)


def model_decision_tree(harian, label):
    X = harian[dt.FITUR_LENGKAP]
    split, split_k = dt.pisahkan_data(X, label)
    X_tr, X_te, y_tr, y_te = split
    pencarian, _ = dt.tuning(X_tr, y_tr)
    params = dict(pencarian.best_params_)
    model, _, alpha = dt.pangkas_pohon(X_tr, y_tr, params)
    params["ccp_alpha"] = alpha

    y_pred = model.predict(X_te)
    met_uji = dt.hitung_metrik(y_te, y_pred, "Decision Tree (uji stratified)")

    X_tr_k, X_te_k, y_tr_k, y_te_k = split_k
    m_k = DecisionTreeClassifier(random_state=RS, **params).fit(X_tr_k, y_tr_k)
    met_kron = dt.hitung_metrik(y_te_k, m_k.predict(X_te_k), "Decision Tree (uji kronologis)")

    # prediksi out-of-sample untuk SEMUA hari (5-fold CV) -> dipakai di sumbu
    # perbandingan bersama, supaya Decision Tree tidak dinilai pada data latihnya
    cv = StratifiedKFold(5, shuffle=True, random_state=RS)
    pred_cv = cross_val_predict(DecisionTreeClassifier(random_state=RS, **params),
                                X, label, cv=cv)
    pred_cv = pd.Series(pred_cv, index=X.index)
    aturan = export_text(model, feature_names=list(X.columns), decimals=2)
    return model, params, met_uji, met_kron, pred_cv, aturan, (y_te, y_pred)


# ============================================================================
# 3. EVALUASI BERSAMA
# ============================================================================
def kualitas_kelompok(X, labels):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    return dict(silhouette=silhouette_score(X, labels),
                davies_bouldin=davies_bouldin_score(X, labels),
                calinski_harabasz=calinski_harabasz_score(X, labels))


def kesesuaian_who(kelompok, label):
    """ARI, NMI, dan purity (tiap kelompok dipetakan ke kelas WHO mayoritasnya)."""
    kelompok = pd.Series(kelompok, index=label.index).astype(str)
    label = label.astype(str)
    mayor = pd.crosstab(kelompok, label).idxmax(axis=1)
    tebak = kelompok.map(mayor)
    return dict(ari_who=adjusted_rand_score(label, kelompok),
                nmi_who=normalized_mutual_info_score(label, kelompok),
                purity_who=accuracy_score(label, tebak),
                f1_macro_who=f1_score(label, tebak, average="macro"))


def stabilitas(fungsi_label, n_total, label_penuh):
    """ARI rata-rata antara model dari sampel 90% dan model penuh (10 ulangan)."""
    rng = np.random.default_rng(RS)
    skor = []
    for _ in range(N_BOOT):
        idx = np.sort(rng.choice(n_total, int(FRAKSI_BOOT * n_total), replace=False))
        skor.append(adjusted_rand_score(label_penuh, fungsi_label(idx)))
    return float(np.mean(skor)), float(np.std(skor))


# ============================================================================
# 4. GRAFIK
# ============================================================================
def grafik(profil, nama_km, nama_ifkm, label, pred_cv, fitur_if, anomali, skor,
           pilih_k, tabel):
    # (a) centroid K-Means langsung vs IF + K-Means
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    warna_km = {"Rendah–Sedang": "#3a9bd5", "Tinggi": "#7b3f22", "Ekstrem": "#d4206f"}
    for n, w in warna_km.items():
        s = profil[nama_km == n]
        ax[0].plot(JAM, s.mean(), color=w, lw=2.2, label=f"{n} ({len(s)})")
    for n in ["Bersih", "Sedang", "Polusi Tinggi"]:
        s = profil[nama_ifkm == n]
        ax[1].plot(JAM, s.mean(), color=WARNA[n], lw=2.2, label=f"{n} ({len(s)})")
    for a, t in zip(ax, ["K-Means langsung (223 hari)",
                         f"Isolation Forest + K-Means ({int((~anomali).sum())} hari normal)"]):
        a.axhline(15, ls=":", color="grey"); a.text(0.2, 17, "Batas harian WHO 15", fontsize=8, color="grey")
        a.set_title(t); a.set_xlabel("Jam"); a.set_ylabel("PM2.5 (µg/m³)")
        a.set_xticks(range(0, 24, 3)); a.legend(frameon=False); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(p("01_centroid_kmeans_vs_ifkmeans.png"), dpi=150); plt.close(fig)

    # (a2) centroid IF + K-Means saja, dengan rentang interkuartil
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for n in ["Bersih", "Sedang", "Polusi Tinggi"]:
        s = profil[nama_ifkm == n]
        ax.fill_between(JAM, s.quantile(.25), s.quantile(.75), color=WARNA[n], alpha=.12)
        ax.plot(JAM, s.mean(), color=WARNA[n], lw=2.4, label=f"{n} ({len(s)} hari)")
    ax.axhline(15, ls=":", color="grey"); ax.text(0.2, 16.5, "Batas harian WHO 15 µg/m³", fontsize=8, color="grey")
    ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("Jam"); ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_ylim(0, None); ax.grid(alpha=.3); ax.legend(frameon=False)
    ax.set_title("Pola harian tiga tipe hari (garis = centroid, area = kuartil 25–75%)")
    fig.tight_layout(); fig.savefig(p("06_centroid_ifkmeans.png"), dpi=150); plt.close(fig)

    # (b) pemilihan k
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, kol, judul in zip(ax, ["inertia", "silhouette", "davies_bouldin"],
                             ["Elbow (inertia ↓)", "Silhouette (↑)", "Davies-Bouldin (↓)"]):
        a.plot(pilih_k.k, pilih_k[kol], "o-", color="#3a9bd5")
        a.axvline(K, ls=":", color="grey"); a.set_title(judul); a.set_xlabel("k"); a.grid(alpha=.3)
    fig.suptitle("Pemilihan k pada hari normal (setelah Isolation Forest)")
    fig.tight_layout(); fig.savefig(p("02_pemilihan_k.png"), dpi=150); plt.close(fig)

    # (c) anomali
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(fitur_if.pm25_mean[~anomali], fitur_if.pm25_max[~anomali], s=14, c="grey",
               alpha=.6, label=f"Hari normal ({int((~anomali).sum())})")
    ax.scatter(fitur_if.pm25_mean[anomali], fitur_if.pm25_max[anomali], s=40, c=WARNA["Anomali"],
               label=f"Hari anomali ({int(anomali.sum())})")
    for t in fitur_if.index[anomali]:
        ax.annotate(t.strftime("%d %b"), (fitur_if.pm25_mean[t], fitur_if.pm25_max[t]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Rata-rata PM2.5 harian (µg/m³)"); ax.set_ylabel("Puncak PM2.5 (µg/m³)")
    ax.legend(frameon=False); ax.grid(alpha=.3); ax.set_title("Hari anomali menurut Isolation Forest")
    fig.tight_layout(); fig.savefig(p("03_anomali_isolation_forest.png"), dpi=150); plt.close(fig)

    # (d) tabulasi silang kelompok vs kategori WHO
    urut_who = dt.NAMA_LABEL
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
    for a, (judul, kel, baris) in zip(ax, [
            ("K-Means langsung", nama_km, ["Rendah–Sedang", "Tinggi", "Ekstrem"]),
            ("Isolation Forest + K-Means", nama_ifkm, ["Bersih", "Sedang", "Polusi Tinggi", "Anomali"]),
            ("Decision Tree (prediksi CV)", pred_cv, urut_who)]):
        ct = pd.crosstab(kel, label.astype(str)).reindex(index=baris, columns=urut_who, fill_value=0)
        sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a)
        a.set_title(judul); a.set_xlabel("Kategori WHO sebenarnya"); a.set_ylabel("")
        a.tick_params(axis="y", rotation=0)
    fig.tight_layout(); fig.savefig(p("04_kelompok_vs_kategori_who.png"), dpi=150); plt.close(fig)

    # (e) ringkasan metrik bersama
    t = tabel.set_index("model")
    kolom = [("silhouette", "Silhouette (↑)"), ("stabilitas_ari", "Stabilitas ARI (↑)"),
             ("nmi_who", "NMI vs WHO (↑)"), ("purity_who", "Purity/akurasi vs WHO (↑)")]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    warna_model = ["#9aa5b1", "#3a9bd5", "#2e8b57"]
    for a, (kol, judul) in zip(ax, kolom):
        a.barh(t.index, t[kol], color=warna_model)
        for i, v in enumerate(t[kol]):
            a.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
        a.set_title(judul); a.set_xlim(0, 1.1); a.invert_yaxis()
    fig.suptitle("Perbandingan tiga model pada 223 hari yang sama")
    fig.tight_layout(); fig.savefig(p("05_perbandingan_tiga_model.png"), dpi=150); plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================
def main():
    os.makedirs(OUT, exist_ok=True)
    dt.tahap(1, "DATA TERPADU")
    per_jam, profil, harian, fitur_if, label = siapkan_data()
    X_prof = profil.values

    dt.tahap(2, "MODEL 1: K-MEANS LANGSUNG")
    km0, nama_km = model_kmeans_langsung(profil)
    print(nama_km.value_counts().to_string())

    dt.tahap(3, "MODEL 2: ISOLATION FOREST + K-MEANS")
    iso, km1, anomali, skor, nama_ifkm, pilih_k = model_if_kmeans(profil, fitur_if)
    print(f"   Hari anomali: {anomali.sum()}")
    print(nama_ifkm.value_counts().to_string())
    print(pilih_k.round(3).to_string(index=False))

    dt.tahap(4, "MODEL 3: DECISION TREE")
    dtree, params, met_uji, met_kron, pred_cv, aturan, (y_te, y_pred) = \
        model_decision_tree(harian, label)
    print(aturan)

    dt.tahap(5, "EVALUASI BERSAMA")
    n = len(profil)
    normal = ~anomali

    def boot_km(idx):
        return KMeans(K, n_init=20, random_state=RS).fit(X_prof[idx]).predict(X_prof)

    def boot_ifkm(idx):
        iso_b = IsolationForest(contamination=CONTAMINATION, random_state=RS).fit(fitur_if.iloc[idx])
        an_b = iso_b.predict(fitur_if.iloc[idx]) == -1
        km_b = KMeans(K, n_init=20, random_state=RS).fit(X_prof[idx][~an_b])
        return km_b.predict(X_prof[normal])      # dibandingkan pada hari normal model penuh

    X_dt = harian[dt.FITUR_LENGKAP]

    def boot_dt(idx):
        m = DecisionTreeClassifier(random_state=RS, **params).fit(X_dt.iloc[idx], label.iloc[idx])
        return m.predict(X_dt)

    stab_km = stabilitas(boot_km, n, km0.labels_)
    stab_ifkm = stabilitas(boot_ifkm, n, km1.labels_)
    stab_dt = stabilitas(boot_dt, n, dtree.predict(X_dt))

    baris = []
    for nama_model, kel, mask, stab in [
            ("K-Means langsung", nama_km, np.ones(n, bool), stab_km),
            ("Isolation Forest + K-Means", nama_ifkm, normal, stab_ifkm),
            ("Decision Tree", pred_cv, np.ones(n, bool), stab_dt)]:
        r = {"model": nama_model, "hari_dikelompokkan": int(mask.sum()),
             "ukuran_kelompok": " / ".join(str(v) for v in
                                           kel[mask].value_counts().values)}
        r.update(kualitas_kelompok(X_prof[mask], kel[mask]))
        r["stabilitas_ari"], r["stabilitas_ari_std"] = stab
        r.update(kesesuaian_who(kel, label))
        baris.append(r)
    tabel = pd.DataFrame(baris)
    tabel.round(4).to_csv(p("perbandingan_tiga_model.csv"), index=False)
    pd.set_option("display.width", 220)
    print(tabel.round(3).to_string(index=False))

    # --- tabel pendukung ---
    pilih_k.round(4).to_csv(p("pemilihan_k_ifkmeans.csv"), index=False)
    pd.DataFrame([met_uji, met_kron]).round(4).to_csv(p("metrik_decision_tree.csv"), index=False)
    with open(p("aturan_decision_tree.txt"), "w", encoding="utf-8") as f:
        f.write(f"Parameter: {params}\n\n{aturan}")

    def profil_kelompok(nama, urut):
        rows = []
        for c in urut:
            s = profil[nama == c]
            if s.empty:
                continue
            cen = s.mean()
            rows.append(dict(kelompok=c, hari=len(s), rata2_pm25=cen.mean(),
                             puncak=cen.max(), jam_puncak=int(cen.idxmax()),
                             terendah=cen.min(), jam_terendah=int(cen.idxmin()),
                             pm10=harian.loc[s.index, "pm10_mean"].mean(),
                             kelembapan=harian.loc[s.index, "hum_mean"].mean()))
        return pd.DataFrame(rows)

    prof_km = profil_kelompok(nama_km, ["Rendah–Sedang", "Tinggi", "Ekstrem"])
    prof_if = profil_kelompok(nama_ifkm, ["Bersih", "Sedang", "Polusi Tinggi", "Anomali"])
    prof_km.round(2).to_csv(p("profil_kmeans_langsung.csv"), index=False)
    prof_if.round(2).to_csv(p("profil_ifkmeans.csv"), index=False)
    print(prof_km.round(1).to_string(index=False)); print(prof_if.round(1).to_string(index=False))

    an = fitur_if[anomali].assign(skor=skor[anomali]).sort_values("skor", ascending=False)
    an["jenis"] = np.where(an.pm25_mean < fitur_if.pm25_mean.median(),
                           "Udara bersih tak biasa", "Lonjakan polusi")
    an["kategori_who"] = label[an.index].astype(str)
    an["kelompok_kmeans_langsung"] = nama_km[an.index]
    an.round(2).to_csv(p("hari_anomali.csv"))
    print(an[["skor", "pm25_mean", "pm25_max", "jenis", "kategori_who",
              "kelompok_kmeans_langsung"]].round(2).to_string())

    ct = {}
    for nm, kel in [("kmeans", nama_km), ("ifkmeans", nama_ifkm), ("dtree_cv", pred_cv)]:
        c = pd.crosstab(kel, label.astype(str)).reindex(columns=dt.NAMA_LABEL, fill_value=0)
        c.to_csv(p(f"silang_{nm}_vs_who.csv")); ct[nm] = c
        print(c)

    hasil_hari = pd.DataFrame({
        "pm25_mean": harian.pm25_mean, "kategori_who": label.astype(str),
        "kmeans_langsung": nama_km, "ifkmeans": nama_ifkm,
        "skor_anomali": skor, "dtree_prediksi_cv": pred_cv})
    hasil_hari.round(3).to_csv(p("hasil_per_hari.csv"))

    # --- ringkasan json (dipakai untuk mengisi laporan) ---
    cm = confusion_matrix(y_te, y_pred, labels=dt.NAMA_LABEL)
    ringkas = dict(
        n_hari=n, n_anomali=int(anomali.sum()),
        jam_kosong_awal=int(per_jam.pm25.isna().sum()),
        distribusi_who=label.value_counts().reindex(dt.NAMA_LABEL).to_dict(),
        dt_params={k: (v if not isinstance(v, float) else round(v, 6)) for k, v in params.items()},
        dt_daun=int(dtree.get_n_leaves()), dt_kedalaman=int(dtree.get_depth()),
        dt_uji=met_uji, dt_kron=met_kron, dt_cm=cm.tolist(),
        dt_importance=pd.Series(dtree.feature_importances_, index=X_dt.columns)
            .sort_values(ascending=False).head(5).round(4).to_dict(),
        tabel=tabel.to_dict(orient="records"),
        pilih_k=pilih_k.to_dict(orient="records"),
        profil_km=prof_km.to_dict(orient="records"),
        profil_if=prof_if.to_dict(orient="records"),
        anomali=an.reset_index().assign(tanggal=lambda d: d.tanggal.dt.strftime("%Y-%m-%d"))
            .to_dict(orient="records"),
        silang={k: v.to_dict() for k, v in ct.items()},
    )
    with open(p("ringkasan.json"), "w", encoding="utf-8") as f:
        json.dump(ringkas, f, ensure_ascii=False, indent=1, default=float)

    dt.tahap(6, "GRAFIK")
    mentah = dt.bersihkan_dasar(dt.load_data(dt.cari_file_input(None)))
    hari = mentah.loc["2025-07-25", "pm25"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(hari.index, hari.values, color="#7b3f22", lw=1.8)
    ax.axhline(1000, ls="--", color="grey", lw=1)
    ax.text(hari.index[2], 1030, "Ambang buang: PM2.5 ≥ 1000 µg/m³", fontsize=8, color="grey")
    ax.set_ylabel("PM2.5 (µg/m³)"); ax.grid(alpha=.3)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_title("PM2.5 per 15 menit, 25 Juli 2025: sensor tertahan di 1798 (saturasi)")
    fig.tight_layout(); fig.savefig(p("00_saturasi_25juli.png"), dpi=150); plt.close(fig)
    grafik(profil, nama_km, nama_ifkm, label, pred_cv, fitur_if, anomali, skor, pilih_k, tabel)
    print(f"   Output: {os.path.abspath(OUT)}")
    for f in sorted(os.listdir(OUT)):
        print(f"      - {f}")


if __name__ == "__main__":
    main()
