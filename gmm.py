import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

# Set random seed for reproducibility

np.random.seed(21)
# Generate synthetic data
n_samples = 1500

# Define parameters for three Gaussian clusters
mean1 = [-2, 2]
cov1 = [[1, 0.9], [0.9, 1]]  # High correlation
mean2 = [5, 5]
cov2 = [[1, 0], [0, 1]]  # No correlation
mean3 = [-5, 5]
cov3 = [[1, -0.8], [-0.8, 1]]  # Negative correlation

# Generate points for each cluster
X1 = np.random.multivariate_normal(mean1, cov1, n_samples // 3)
X2 = np.random.multivariate_normal(mean2, cov2, n_samples // 3)
X3 = np.random.multivariate_normal(mean3, cov3, n_samples // 3)

# Combine the points to create the dataset
X = np.vstack((X1, X2, X3))

# Plot the generated data
plt.scatter(X[:, 0], X[:, 1], s=10)
plt.title("Generated Data")
plt.show()

# Fit a GMM model
gmm = GaussianMixture(n_components=3, random_state=42)
gmm_labels = gmm.fit_predict(X)
# Plot GMM clustering results
plt.scatter(X[:, 0], X[:, 1], c=gmm_labels, s=10, cmap='viridis')
plt.title("GMM Clustering")
plt.show()

# Fit a K-means model
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans_labels = kmeans.fit_predict(X)
# Plot K-means clustering results
plt.scatter(X[:, 0], X[:, 1], c=kmeans_labels, s=10, cmap='viridis')
plt.title("K-means Clustering")
plt.show()
