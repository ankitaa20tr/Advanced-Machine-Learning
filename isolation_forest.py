# !gdown 1c6cjIULb3-fjyaVITdui_AFcKMz_lxlg

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["figure.figsize"] = (12, 8)
df = pd.read_csv('/content/AnomalyDetection.csv')
df.head()

plt.scatter(df.Mileage, df.Price, s=40)
plt.xlabel('Mileage')
plt.ylabel("Price")
plt.show()

from sklearn.ensemble import IsolationForest
i_f = IsolationForest(contamination=0.08, random_state=42)
y_if = i_f.fit_predict(df)
# contamination range = 0,0.5
df['is_outlier_if'] = y_if
df.head()
df['is_outlier_if'].value_counts()

plt.scatter(df.Mileage, df.Price, s=40, c=df['is_outlier_if'])
plt.xlabel('Mileage')
plt.ylabel("Price")
plt.show()

from sklearn.neighbors import LocalOutlierFactor
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.065)
y_lof = lof.fit_predict(df)
df['is_outlier_if'] = y_lof

plt.scatter(df.Mileage, df.Price, s=40)
plt.xlabel('Mileage')
plt.ylabel("Price")
plt.show()