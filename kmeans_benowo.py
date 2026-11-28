# ============================================================
# K-Means Clustering Pola Harian PM2.5 - Benowo, Surabaya
# Data: historical_hourly_data_Benowo.csv (AirVisual Pro, ITS)
# Jalankan di Google Colab, sel demi sel (tiap "# %%" = 1 sel)
# ============================================================

# %% 1. IMPORT & UPLOAD DATA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

try:
    from google.colab import files
    uploaded = files.upload()               # pilih file CSV-nya
    NAMA_FILE = list(uploaded.keys())[0]
except ImportError:
    NAMA_FILE = "historical_hourly_data_Benowo.csv"   # kalau jalan di luar Colab

df = pd.read_csv(NAMA_FILE)
print(df.shape)
df.head()

# %% 2. CLEANING
df["Datetime"] = pd.to_datetime(df["Datetime"], format="%m/%d/%Y %H:%M")
df = (df.drop_duplicates("Datetime")
        .sort_values("Datetime")
        .set_index("Datetime"))

# Buang kolom yang kosong / duplikat / turunan PM2.5
df = df.drop(columns=["Timezone", "Temperature (Fahrenheit)", "Outdoor PM2.5 (ug/m3)",
                      "HCHO (ppb)", "TVOC (ppb)", "AQI US", "AQI CN"], errors="ignore")
df.columns = ["pm25", "pm10", "co2", "temp", "hum"]

# Ratakan jadi tiap jam (jam yang hilang muncul sebagai NaN)
df = df.asfreq("h")
print("Jam yang hilang:", df["pm25"].isna().sum())

# Isi celah kecil (maks 3 jam berturut-turut) dengan interpolasi
df = df.interpolate(limit=3)
print("Sisa NaN setelah interpolasi:", df["pm25"].isna().sum())
print("Rentang data:", df.index.min(), "s/d", df.index.max())

# %% 3. EDA SINGKAT
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
df.groupby(df.index.hour)["pm25"].mean().plot(ax=ax[0], marker="o")
ax[0].set_title("Rata-rata PM2.5 per jam"); ax[0].set_xlabel("Jam"); ax[0].set_ylabel("µg/m³")
df.groupby(df.index.month)["pm25"].mean().plot(ax=ax[1], kind="bar", color="tab:orange")
ax[1].set_title("Rata-rata PM2.5 per bulan"); ax[1].set_xlabel("Bulan")
plt.tight_layout(); plt.show()

sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Korelasi antar variabel"); plt.show()

# %% 4. BENTUK DATA HARIAN: 1 baris = 1 hari, 24 kolom = PM2.5 jam 00..23
df["tanggal"] = df.index.date
df["jam"] = df.index.hour
harian = df.pivot_table(index="tanggal", columns="jam", values="pm25")
harian = harian.dropna()                    # hanya hari yang 24 jamnya lengkap
harian.index = pd.to_datetime(harian.index)
print("Jumlah hari yang dipakai:", len(harian))

X = harian.values                           # satuan sama (µg/m³), jadi tidak perlu scaling

# %% 5. CARI JUMLAH CLUSTER TERBAIK (Elbow + Silhouette + Davies-Bouldin)
K = range(2, 9)
inertia, sil, dbi = [], [], []
for k in K:
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))
    dbi.append(davies_bouldin_score(X, km.labels_))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(K, inertia, "o-");                  ax[0].set_title("Elbow (Inertia)")
ax[1].plot(K, sil, "o-", color="tab:green");   ax[1].set_title("Silhouette (makin tinggi makin baik)")
ax[2].plot(K, dbi, "o-", color="tab:red");     ax[2].set_title("Davies-Bouldin (makin rendah makin baik)")
for a in ax: a.set_xlabel("k")
plt.tight_layout(); plt.show()

print(pd.DataFrame({"k": list(K), "inertia": inertia, "silhouette": sil, "davies_bouldin": dbi}).round(3))

# %% 6. MODEL K-MEANS FINAL
K_FINAL = 3          # <- ganti sesuai hasil grafik di atas (3 paling mudah diinterpretasi)

kmeans = KMeans(n_clusters=K_FINAL, n_init=20, random_state=42)
label = kmeans.fit_predict(X)

# Urutkan nomor cluster dari rata-rata PM2.5 terendah -> tertinggi
urut = np.argsort(kmeans.cluster_centers_.mean(axis=1))
peta = {old: new for new, old in enumerate(urut)}
harian["cluster"] = [peta[l] for l in label]
centroid = kmeans.cluster_centers_[urut]

nama_cluster = {0: "Bersih", 1: "Sedang", 2: "Polusi Tinggi"} if K_FINAL == 3 \
               else {i: f"Cluster {i}" for i in range(K_FINAL)}

print("Silhouette final:", round(silhouette_score(X, harian["cluster"]), 3))
print(harian["cluster"].map(nama_cluster).value_counts())

# %% 7. PROFIL TIAP CLUSTER (centroid = pola harian khas)
plt.figure(figsize=(11, 5))
for c in range(K_FINAL):
    for _, row in harian[harian.cluster == c].drop(columns="cluster").sample(
            min(30, (harian.cluster == c).sum()), random_state=0).iterrows():
        plt.plot(range(24), row.values, color=f"C{c}", alpha=0.08)
    plt.plot(range(24), centroid[c], color=f"C{c}", lw=3,
             label=f"{c}: {nama_cluster[c]} (n={(harian.cluster == c).sum()})")
plt.axhline(15, ls="--", color="gray", label="Batas harian WHO (15 µg/m³)")
plt.xticks(range(24)); plt.xlabel("Jam"); plt.ylabel("PM2.5 (µg/m³)")
plt.title("Pola harian PM2.5 tiap cluster (garis tebal = centroid)")
plt.legend(); plt.grid(alpha=0.3); plt.show()

ringkas = pd.DataFrame({
    "jumlah_hari": harian.groupby("cluster").size(),
    "rata2_pm25":  centroid.mean(axis=1),
    "jam_puncak":  centroid.argmax(axis=1),
    "nilai_puncak": centroid.max(axis=1),
    "jam_terendah": centroid.argmin(axis=1),
}).rename(index=nama_cluster)
print(ringkas.round(1))

# %% 8. KAITKAN CLUSTER DENGAN CUACA & WAKTU (bahan pembahasan)
cuaca = df.groupby("tanggal")[["temp", "hum", "co2", "pm10"]].mean()
cuaca.index = pd.to_datetime(cuaca.index)
hasil = harian[["cluster"]].join(cuaca)
hasil["bulan"] = hasil.index.month
hasil["hari"] = hasil.index.dayofweek          # 0 = Senin
hasil["akhir_pekan"] = hasil["hari"] >= 5
hasil["periode"] = np.where(hasil.index < "2020-03-15", "Sebelum PSBB", "Sejak PSBB/COVID")
hasil["nama_cluster"] = hasil["cluster"].map(nama_cluster)

print("Rata-rata cuaca per cluster:")
print(hasil.groupby("nama_cluster")[["temp", "hum", "co2", "pm10"]].mean().round(1))

fig, ax = plt.subplots(1, 3, figsize=(17, 4))
pd.crosstab(hasil.bulan, hasil.nama_cluster, normalize="index").plot(
    kind="bar", stacked=True, ax=ax[0]); ax[0].set_title("Proporsi cluster per bulan")
pd.crosstab(hasil.akhir_pekan.map({False: "Hari kerja", True: "Akhir pekan"}),
            hasil.nama_cluster, normalize="index").plot(
    kind="bar", stacked=True, ax=ax[1]); ax[1].set_title("Hari kerja vs akhir pekan")
pd.crosstab(hasil.periode, hasil.nama_cluster, normalize="index").plot(
    kind="bar", stacked=True, ax=ax[2]); ax[2].set_title("Sebelum vs sejak PSBB")
for a in ax: a.legend(fontsize=8); a.tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.show()

# %% 9. VISUALISASI PCA 2D
pc = PCA(n_components=2).fit_transform(X)
plt.figure(figsize=(7, 5))
for c in range(K_FINAL):
    m = harian.cluster.values == c
    plt.scatter(pc[m, 0], pc[m, 1], s=15, alpha=0.7, label=nama_cluster[c])
plt.title("Proyeksi PCA hari-hari berdasarkan pola PM2.5")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.legend(); plt.show()

# %% 10. TIMELINE CLUSTER
plt.figure(figsize=(14, 3))
plt.scatter(hasil.index, hasil.cluster, c=hasil.cluster, cmap="viridis", s=12)
plt.yticks(range(K_FINAL), [nama_cluster[i] for i in range(K_FINAL)])
plt.axvline(pd.Timestamp("2020-03-15"), color="red", ls="--", label="Mulai PSBB")
plt.title("Cluster tiap hari sepanjang periode data"); plt.legend(); plt.show()

# %% 11. SIMPAN HASIL
hasil.to_csv("hasil_kmeans_benowo.csv")
try:
    files.download("hasil_kmeans_benowo.csv")
except Exception:
    print("Hasil disimpan ke hasil_kmeans_benowo.csv")
