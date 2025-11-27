# ques 1
import matplotlib.pyplot as plt
li=[(1,2),(2,3),(-1,-2),(3,4),(4,-2),(3,-3),(-5,-4),(3,10),(-3,-4),(7,9),(6,5),(3,-4),(-4,-3),(-1,-5),(-5,-8),(6,7),(4,-5),(0,0)]
x=[f[0] for f in li]
y=[l[1] for l in li]
plt.scatter(x=x,y=y)
plt.scatter(x=(-3,3),y=(-5,4))
plt.show()
def eucledian(fixed,point):
 return ((fixed[0]-point[0])**2 + (fixed[1]-point[1])**2)**0.5
x = []
for i in li:
 x.append((i, min(eucledian([3,4],i), eucledian([-3,-5],i))))
sorted(x, key=lambda x: x[1], reverse=True)

# ques 2
import numpy as np
import pandas as pd
initial_centroids = np.array( [(1, 1), (-1, 1), (-1, 2)]) #modify as per the options

df = pd.read_csv('/content/data_(1).csv')
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3, init = initial_centroids, random_state=0).fit(df)
lab = kmeans.labels_
colr = np.array(['r']*df.shape[0])
colr[lab==0] = 'y'
colr[lab==1] = 'b'
colr[lab==2] = 'c'
centroids = kmeans.cluster_centers_
import matplotlib.pyplot as plt
df.plot.scatter('X', 'Y', c = colr)
plt.axvline(x = 0, c = 'g')
plt.axhline(y = 0, c = 'g')
plt.scatter(centroids[:, 0], centroids[:, 1], c = 'r')
