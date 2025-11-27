import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture

# create dataset with irregular shape & noise
X, y_true = make_moons(n_samples=300, noise=0.80, random_state=42)

# adding outliers
np.random.seed(42)
noise = np.random.uniform(low=0.5, high=2.0, size=(20, 2))
X = np.vstack([X, noise])

plt.scatter(X[:, 0], X[:, 1], s=50)
plt.title("Dataset: MOons with noise (irr shapes)")
plt.show()

# Initialise kmeans & fit_predict (n_clusters=2, random_State)
kmeans = KMeans(n_clusters=2, random_state=42)
y_kmeans = kmeans.fit_predict(X)

# visualization code
plt.scatter(X[:,0], X[:,1], c=y_kmeans, cmap='viridis', s=50)
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], c='red', marker='X', s=200)
plt.title("K-Means Clustering (Fails on non-circular clusters & noise)")
plt.show()

# Initialise GaussianMix & fit_predict (n_components=2, random_state)
gmm = GaussianMixture(n_components=2, random_state=42)
y_gmm = gmm.fit_predict(X)

plt.scatter(X[:,0], X[:,1], c=y_gmm, cmap='viridis', s=50)
plt.title("GMM Clustering (Soft assignment, still struggles with irregular shapes & noise)")
plt.show()

# Initialise DBSCAN & fit_predict (eps, min_points)
dbscan = DBSCAN(eps=0.2, min_samples=6)
y_dbscan = dbscan.fit_predict(X)

plt.scatter(X[:,0], X[:,1], c=y_dbscan, cmap='plasma', s=50)
plt.title("DBSCAN Clustering (Detects irregular shapes + noise)")
plt.show()


