import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns

df = pd.read_csv('E-commerce.csv')
print(df.head())

# Segment cutomers -> premium and non premium
# High and low spenders, active & non active
# new & old, implusive and mature --> club them

# remove redudant columns
X = df.drop("ID", axis=1)

# perform scaling
# StandardScaler converts all columns to mean=0, std=1
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6 columns --> lesser --> in this case 2 columns
# Useful for plotting clusters in 2D
from sklearn.decomposition import PCA
pca = PCA(2)
components_pca = pca.fit_transform(X_scaled)

# Visualization Function
def viz_clusters(clusters):
    plt.scatter(clusters['X1'], clusters['X2'], c=clusters['label'], s=40)
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('Visualizing clusters')

# fit() trains the KMeans model
# https://chatgpt.com/c/6908bc9d-7d48-8322-afba-1b9511408092
from sklearn.cluster import KMeans
kmeans_iter1 = KMeans(n_clusters=3, init="random", n_init=1, algorithm="lloyd", random_state=0)
kmeans_iter2 = KMeans(n_clusters=5, init="random", n_init=1, algorithm="lloyd", random_state=0)
kmeans_iter3 = KMeans(n_clusters=8, init="random", n_init=1, algorithm="lloyd", random_state=0)
kmeans_iter1.fit(X_scaled)
kmeans_iter2.fit(X_scaled)
kmeans_iter3.fit(X_scaled)

# cluster has - label , which cluster each point belongs to
# x1, x2 - pca labelle features
cluster_1 = pd.DataFrame(components_pca, columns=['X1', 'X2'])
cluster_1['label'] = kmeans_iter1.labels_
print(cluster_1.head())
cluster_1['label'].value_counts()

cluster_2 = pd.DataFrame(components_pca, columns=['X1', 'X2'])
cluster_2['label'] = kmeans_iter2.labels_
print(cluster_2.head())
cluster_1['label'].value_counts()

cluster_3 = pd.DataFrame(components_pca, columns=['X1', 'X2'])
cluster_3['label'] = kmeans_iter3.labels_
print(cluster_3.head())
cluster_1['label'].value_counts()

# Draws subplots to compare cluster shapes.
# Each subplot shows clusters formed with different K values.
# The subplot grid (321, 322, 323) defines 3 rows × 2 columns; you’re only using half. It’s fine, but you could use (131), (132), (133) for a single row.
plt.figure(figsize=[12, 10])
plt.subplot(321)
viz_clusters(cluster_1)
plt.subplot(322)
viz_clusters(cluster_2)
plt.subplot(323)
viz_clusters(cluster_3)

# Elbow curve using WCSS
# Inertia = Within cluster sum of squares
# K increases, inertia decreases, but too large K overfits.
kmeans_per_k = [KMeans(n_clusters=k, random_state=42).fit(X)
for k in range(1, 10)]

# inertia reduces to zero when all points are clusters
inertias = [model.inertia_ for model in kmeans_per_k]
print(inertias)

plt.figure(figsize=(12, 8))
plt.plot(range(1, 10), inertias, "bo-")
plt.xlabel("$k$", fontsize=14)
plt.ylabel("Inertia", fontsize=14)
plt.annotate('Elbow',
xy=(3, inertias[2]),
xytext=(0.55, 0.55),
textcoords='figure fraction',
fontsize=16,
arrowprops=dict(facecolor='black', shrink=0.1)
)
plt.show()

from sklearn.metrics import silhouette_score
silhouette_scores = [silhouette_score(X, model.labels_)
for model in kmeans_per_k[1:]]

plt.figure(figsize=(10, 6))
plt.plot(range(2, 10), silhouette_scores, "bo-")
plt.xlabel("$k$", fontsize=14)
plt.ylabel("Silhouette score", fontsize=14)
plt.show()