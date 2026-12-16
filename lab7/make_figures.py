"""Перерисовка рисунков ЛР7 в размерах под лист A4."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42
NUM = ["culmen_length_mm", "culmen_depth_mm", "flipper_length_mm", "body_mass_g"]

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

df = pd.read_csv(BASE / "penguins.csv")
df["sex"] = df["sex"].replace(".", np.nan)
data = df.drop(columns="sex").dropna().reset_index(drop=True)

q1 = data[NUM].quantile(0.25)
q3 = data[NUM].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
mask = ((data[NUM] < lower) | (data[NUM] > upper)).any(axis=1)
data = data.loc[~mask].reset_index(drop=True)

scaler = StandardScaler()
X = scaler.fit_transform(data[NUM])

pca_full = PCA(random_state=RANDOM_STATE).fit(X)
pca = PCA(n_components=2, random_state=RANDOM_STATE)
P = pca.fit_transform(X)

km_rows = []
for k in range(2, 11):
    m = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
    lab = m.fit_predict(X)
    km_rows.append((k, m.inertia_, silhouette_score(X, lab)))

kmeans = KMeans(n_clusters=3, n_init=20, random_state=RANDOM_STATE)
labels_km = kmeans.fit_predict(X)
sil = silhouette_samples(X, labels_km)
sil_avg = silhouette_score(X, labels_km)

Z = linkage(X, method="ward", metric="euclidean")
cut_height = (Z[-3, 2] + Z[-2, 2]) / 2
hier = AgglomerativeClustering(n_clusters=3, linkage="ward")
labels_hier = hier.fit_predict(X)

min_samples = 2 * X.shape[1]
nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
dist, _ = nn.kneighbors(X)
k_dist = np.sort(dist[:, -1])
dbscan = DBSCAN(eps=0.6, min_samples=min_samples)
labels_db = dbscan.fit_predict(X)
core = labels_db != -1

print("очистка:", data.shape)
print("PCA:", np.round(pca_full.explained_variance_ratio_ * 100, 2))
print("kmeans:", np.bincount(labels_km), round(sil_avg, 4))
print("ward:", np.bincount(labels_hier), round(silhouette_score(X, labels_hier), 4))
print("dbscan:", np.bincount(labels_db[core]), int((~core).sum()),
      round(silhouette_score(X[core], labels_db[core]), 4))
print("ARI:", round(adjusted_rand_score(labels_km, labels_hier), 4),
      round(adjusted_rand_score(labels_km[core], labels_db[core]), 4))


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", name)


# 1-2. Диаграммы размаха
fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.1))
for ax, col in zip(axes, NUM):
    sns.boxplot(y=df[col], ax=ax, color="#9ecae1", linewidth=0.8, width=0.55)
    ax.set_title(col, fontsize=8)
    ax.set_ylabel("")
fig.tight_layout()
save(fig, "report01.png")

fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.1))
for ax, col in zip(axes, NUM):
    sns.boxplot(y=data[col], ax=ax, color="#9ecae1", linewidth=0.8, width=0.55)
    ax.set_title(col, fontsize=8)
    ax.set_ylabel("")
fig.tight_layout()
save(fig, "report02.png")

# 3. Корреляции
fig, ax = plt.subplots(figsize=(4.7, 3.7))
sns.heatmap(data[NUM].corr(), annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax,
            annot_kws={"size": 7})
ax.set_xticklabels([c.replace("_mm", "").replace("_g", "") for c in NUM], rotation=35,
                   ha="right")
ax.set_yticklabels([c.replace("_mm", "").replace("_g", "") for c in NUM], rotation=0)
fig.tight_layout()
save(fig, "report03.png")

# 4. Дисперсия PCA
expl = pca_full.explained_variance_ratio_ * 100
cum = np.cumsum(expl)
fig, ax1 = plt.subplots(figsize=(5.5, 3.4))
ax1.bar(range(1, 5), expl, alpha=0.75, color="#4C72B0", label="Отдельная компонента")
ax1.set_xlabel("Номер главной компоненты")
ax1.set_ylabel("Доля дисперсии, %")
ax1.set_xticks(range(1, 5))
ax2 = ax1.twinx()
ax2.plot(range(1, 5), cum, "o-", color="#C44E52", label="Накопленная доля",
         markersize=3)
ax2.set_ylabel("Накопленная доля, %")
ax2.set_ylim(0, 105)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="center right")
fig.tight_layout()
save(fig, "report04.png")

# 5. PC1-PC2
fig, ax = plt.subplots(figsize=(5.1, 3.8))
ax.scatter(P[:, 0], P[:, 1], s=8, alpha=0.75, color="#4C72B0")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f} %)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f} %)")
fig.tight_layout()
save(fig, "report05.png")

# 6. Локоть и силуэт
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5))
ks = [r[0] for r in km_rows]
axes[0].plot(ks, [r[1] for r in km_rows], "o-", color="#4C72B0", markersize=3)
axes[0].set_xlabel("Число кластеров k")
axes[0].set_ylabel("Inertia")
axes[0].set_xticks(ks)
axes[1].plot(ks, [r[2] for r in km_rows], "o-", color="#C44E52", markersize=3)
axes[1].set_xlabel("Число кластеров k")
axes[1].set_ylabel("Средний silhouette")
axes[1].set_xticks(ks)
fig.tight_layout()
save(fig, "report06.png")

# 7. Silhouette-профиль
fig, ax = plt.subplots(figsize=(5.1, 3.8))
colors = ["#4C72B0", "#DD8452", "#55A868"]
y_lower = 10
for i in range(3):
    vals = np.sort(sil[labels_km == i])
    y_upper = y_lower + len(vals)
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals, facecolor=colors[i],
                     alpha=0.8)
    ax.text(-0.04, y_lower + 0.5 * len(vals), f"Кластер {i} (n={len(vals)})",
            fontsize=6)
    y_lower = y_upper + 10
ax.axvline(sil_avg, color="red", linestyle="--",
           label=f"Средний silhouette = {sil_avg:.3f}")
ax.set_xlabel("Значение silhouette")
ax.set_ylabel("Наблюдения")
ax.set_yticks([])
ax.legend(loc="lower right")
fig.tight_layout()
save(fig, "report07.png")

# 8. Кластеры k-means
fig, ax = plt.subplots(figsize=(5.1, 3.8))
for c in np.unique(labels_km):
    ax.scatter(P[labels_km == c, 0], P[labels_km == c, 1], s=8, alpha=0.8,
               label=f"Кластер {c}")
centers = pca.transform(kmeans.cluster_centers_)
ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=60, c="black",
           edgecolors="white", linewidths=0.8, label="Центроиды")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f} %)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f} %)")
ax.legend(loc="best")
fig.tight_layout()
save(fig, "report08.png")

# 9. Дендрограмма
fig, ax = plt.subplots(figsize=(6.5, 2.3))
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=5,
           show_contracted=True, color_threshold=cut_height, ax=ax)
ax.axhline(cut_height, color="red", linestyle="--",
           label=f"Линия разреза: {cut_height:.2f}")
ax.set_title("Дендрограмма (метод Ward)", fontsize=9) if False else None
ax.set_xlabel("Кластеры (или размер схлопнутого кластера)")
ax.set_ylabel("Расстояние объединения")
ax.legend(loc="upper right")
fig.tight_layout()
save(fig, "report09.png")

# 10. Кластеры Ward
fig, ax = plt.subplots(figsize=(5.1, 3.8))
for c in np.unique(labels_hier):
    ax.scatter(P[labels_hier == c, 0], P[labels_hier == c, 1], s=8, alpha=0.8,
               label=f"Кластер {c}")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f} %)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f} %)")
ax.legend(loc="best")
fig.tight_layout()
save(fig, "report10.png")

# 11. k-расстояния
fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot(k_dist, color="#4C72B0", linewidth=1)
ax.axhline(0.6, color="red", linestyle="--", label="eps = 0,6")
ax.set_xlabel("Наблюдения, отсортированные по расстоянию")
ax.set_ylabel(f"Расстояние до {min_samples}-го соседа")
ax.legend(loc="upper left")
fig.tight_layout()
save(fig, "report11.png")

# 12. Кластеры DBSCAN
fig, ax = plt.subplots(figsize=(5.1, 3.8))
for c in np.unique(labels_db):
    if c == -1:
        ax.scatter(P[labels_db == c, 0], P[labels_db == c, 1], s=7, c="lightgray",
                   alpha=0.9, label="Шум")
    else:
        ax.scatter(P[labels_db == c, 0], P[labels_db == c, 1], s=8, alpha=0.8,
                   label=f"Кластер {c}")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f} %)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f} %)")
ax.legend(loc="best")
fig.tight_layout()
save(fig, "report12.png")

# 13. Сравнение трёх разбиений
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3))
for ax, labels, title in zip(
    axes,
    (labels_km, labels_hier, labels_db),
    ("K-means, k = 3", "Ward, k = 3", "DBSCAN, eps = 0,6"),
):
    for c in np.unique(labels):
        if c == -1:
            ax.scatter(P[labels == c, 0], P[labels == c, 1], s=5, c="lightgray",
                       alpha=0.9)
        else:
            ax.scatter(P[labels == c, 0], P[labels == c, 1], s=6, alpha=0.8)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
fig.tight_layout()
save(fig, "report13.png")
