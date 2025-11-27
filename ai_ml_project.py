import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os                           # Used for file path operations

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Ignore warnings to keep output clean
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

# 1. DOWNLOAD + LOAD THE DATA
import kagglehub
path = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
print("Path", path)
csv_file = os.path.join(path, "Mall_Customers.csv")
df = pd.read_csv(csv_file)
print(df.shape)
print(df.head())

# Understand customers, use LCustering to segment customers

# Data exploration & cleaning
df.info()
df.describe()
# Check misisng values
df.isnull().sum()
# Check duplicates
df.duplicated().sum > 0
# drop duplicates
np.False_

# rename columns
df.rename(columns = {'Annual Income (k$)': 'Annual_Income', 'Spending Score (1-100)' : 'Spending_Score' }, inplace = True)
# Encode Gender - Male - 1, Female - 0
df['Gender'] = df['Gender'].map({'Male':1 , 'Female':0})
df.head(3)

# Numerical columns -- Histogram
# Data Visualization Important plots:
# 1. Histogram with kde
# 2. Scatter Plot (pair-wise columns)

sns.histplot(data = df, x = 'Age', bins = 20, kde = True)
sns.histplot(data = df, x = 'Annual_Income', bins = 20, kde = True)
sns.histplot(data = df, x = 'Spending_Score', bins = 20, kde = True)
counts = df['Gender'].value_counts( ) #Frequency of each category in categorical columns

plt.figure(figsize=(6,6))
plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90)
plt.title("Gender Distribution")
plt.show()

# Bi-variate Analysis - taking pair-wise columns -> scatter plot
# Scatter plot - Annual Income vs Spending Score
sns.scatterplot(data = df, x = 'Annual_Income', y = 'Spending_Score', hue = 'Gender', s = 50)
sns.scatterplot(data = df, x = 'Age', y = 'Annual_Income', hue = 'Gender', s = 50)

# Multivariate Analysis - heatmap
df = df.drop(['CustomerID'], axis = 1)
correlation = df.corr()
sns.heatmap(correlation, annot = True, cmap = 'coolwarm')

# dimensionality reduction - pca - linear trans, preserves global structure, fast
# Scale the features
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)

# Initialize PCA -> 2 components
pca = PCA(n_components = 4, random_state = 42)
X_pca = pca.fit_transform(df_scaled)

# Calculate expalined-variance-ratio
print(pca.explained_variance_ratio_)

# Plot a scatter plot - PC1 vs PC2
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['Gender'], cmap='viridis')
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
plt.colorbar(label='Gender')
plt.show()

# END TO END IMPLEMENTATION 2
#1 use tsne for data visualisation - non-linear, preserves local structure, data visualization
#2 initialise tsne
tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)  # perplexity is no.of neighbours we r trying to find

#3 fit_transform on scaled data
X_tsne = tsne.fit_transform(df_scaled)

#4 visualise
df['tsne_1'] = X_tsne[:,0]
df['tsne_2'] = X_tsne[:,1]

print(df.head())
sns.scatterplot(data=df, x='tsne_1', y='tsne_2', s=100, hue='Annual_Income')

# Clustering
# k - means --> fast, requires k specification, assumes sphrical structures
#1 Import
from sklearn.cluster import KMeans

#2 Initialise
k_range = range(2, 11)
inertias = []
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(df_scaled)
    inertias.append(kmeans.inertia_)

plt.plot(k_range, inertias, marker='o')
# looks like optimal val of k is 5 or 6 using elbow curve method

optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
kmeans_lables = kmeans.fit_predict(df_scaled)

sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue = kmeans_lables, palette='Set2', s=40)
#3 Fit
#4 WCSS - inertia_
#5 Silhoutte score

# GMM --> probabilistic, soft clustering, clliptical clusters
from sklearn.mixture import GaussianMixture
gmm = GaussianMixture(n_components=3, random_state=42)
gmm.fit(X)
gmm_lables = gmm.fit_predict(df_scaled)
sns.scatterplot(x=X_tsne[:, 0], y=X_tsne[:, 1], hue = gmm_lables, palette='Set2', s=40)

# DBSCAN --> density - based, auto outlier finding, no k needed
from sklearn.cluster import DBSCAN
dbscan = DBSCAN(eps=1, min_samples=5)
dbscan_labels = dbscan.fit_predict(df_scaled)
is_noise = dbscan_labels == -1
is_cluster = dbscan_labels != -1
sns.scatterplot(x=X_pca[is_cluster, 0], y=X_pca[is_cluster, 1], hue = dbscan_labels[is_cluster], palette='Set2', s=80)
sns.scatterplot(x=X_pca[is_noise, 0], y=X_pca[is_noise, 1], palette='Set2', s=80)
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue = dbscan_labels, palette='Set2', s=80)

# Customer segmentation 
# Cluster 0 --> Wealthy but conservative customers (Richess)
# Cluster 1 --> High income & High spending
# Cluster 2 --> Average income & Average spending
# Cluster 3 --> Low income & High spending (Poorest)
# Cluster 4 --> Low income & Low spending

# Anomaly Detection
# IQR code --> simple, uni & multi variate stats methods
X_anomaly = df [['Anomaly_Income', 'Spending_Score']]
Q1 = np.percentile(X_anomaly, 25)
Q3 = np.percentile(X_anomaly, 75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 - 1.5 * IQR
outliers = X_anomaly[(X_anomaly < lower_bound) | (X_anomaly > upper_bound)].any(axis=1)
outliers.sum()

# z-score --> It takes into account normal distribution, simple, uni & multi variate stats methods
z_scores = np.abs((X_anomaly - X_anomaly.mean(axis=0)) / X_anomaly.std(axis=0))
z_outliers = (z_scores > 3).any(axis=1) # Threshold: 3 standard deviations
n_z_outliers = z_outliers.sum()

# Isolation forest --> fast, Only anomalies, excellent for multi dimensional data
from sklearn.ensemble import IsolationForest
iso_forest = IsolationForest(contamination=0.05, random_state=42)
iso_predictions = iso_forest.fit_predict(df_scaled)
iso_outliers = iso_predictions == -1
n_iso_outliers = iso_outliers.sum()
print(n_iso_outliers)

# Local Outtlier Forest (LOF) --> local density variations / local outliers
from sklearn.neighbors import LocalOutlierFactor
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
lof_predictions = lof.fit_predict(df_scaled)
lof_outliers = lof_predictions == -1
n_lof_outliers = lof_outliers.sum()
print(n_lof_outliers)

# Business value is that:
# - Customer segmentation helps target market campaigns
# - Anomaly detection identifies unusual behavior like fraud
# - Dimension reduction enables visualization of complex data