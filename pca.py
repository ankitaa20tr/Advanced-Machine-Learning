import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Generating data with realistic w & h
np.random.seed(10)
weight = np.random.rand(100) * 80 + 40  # Weight (40-120 kg)
height = np.random.rand(100) * 50 + 150  # Height (150-200 cm)
data = np.vstack([weight, height]).T

# PCA on Unscaled Data
pca_unscaled = PCA(n_components=2)
pca_unscaled.fit(data)
explained_variance_unscaled = pca_unscaled.explained_variance_ratio_

# Scaled Data (standardized)
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# PCA on Scaled Data
pca_scaled = PCA(n_components=2)
pca_scaled.fit(scaled_data)
explained_variance_scaled = pca_scaled.explained_variance_ratio_

print("Explained Variance Ratio (Unscaled):", explained_variance_unscaled)
print("Explained Variance Ratio (Scaled):", explained_variance_scaled)

from sklearn import datasets
digits = datasets.load_digits()

X=digits.data
print(X.shape)

import matplotlib.pyplot as plt

plt.set_cmap('binary') # set the colourmap to grayscale white to black

for i in range(10):
  for j in range(10):
   ax = plt.subplot(10,10,1+10*i+j)
   ax.axis('off')
   ax.matshow(digits.images[10*i+j])

plt.show()
plt.close()

scaler = StandardScaler().fit(X)
X_stand = scaler.transform(X)

pca = PCA(n_components = 2)
X_embedded = pca.fit_transform(X_stand)
print(X_embedded.shape)

plt.set_cmap('tab10')

fig, ax = plt.subplots()
scatter = ax.scatter(X_embedded[:,0],X_embedded[:,1],c=digits.target)
legend = ax.legend(*scatter.legend_elements(),loc="upper left")
ax.add_artist(legend)
plt.show()
plt.close()

from sklearn.manifold import TSNE
X_embedded = TSNE().fit_transform(X)
print(X_embedded.shape)
plt.set_cmap('tab10')

fig, ax = plt.subplots()
scatter = ax.scatter(X_embedded[:,0],X_embedded[:,1],c=digits.target)
legend = ax.legend(*scatter.legend_elements(),loc="upper left")
ax.add_artist(legend)
plt.show()
plt.close()