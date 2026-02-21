import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import pylab
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import silhouette_score
import warnings
from sklearn.preprocessing import StandardScaler


dataset = pd.read_csv('household_power_consumption.txt', delimiter = ';', low_memory = False)

print(dataset.isnull().sum())
print()

dataset = dataset.iloc[0:, 2:9].dropna()
print()

dataset_atrib = dataset.values

rng = np.random.default_rng(42)

n = dataset_atrib.shape[0]
size = max(1, int(0.01 * n))  

idx = rng.choice(n, size=size, replace=False)
dataset_sample = dataset_atrib[idx]

X = StandardScaler().fit_transform(dataset_sample)
pca = PCA(n_components=2).fit_transform(X)

mu = pca.mean(axis=0)
tss = ((pca - mu) ** 2).sum()

k_range = range(1, 12)
explained = []

for k in k_range:
    km = KMeans(n_clusters=k, n_init="auto", random_state=42).fit(pca)
    wss = km.inertia_           
    bss = tss - wss             
    explained.append(bss / tss * 100)  

plt.figure()
plt.plot(list(k_range), explained, "b*-")
plt.ylim(0, 100)
plt.grid(True)
plt.xlabel("Number of Clusters (k)")
plt.ylabel("% of Explained Variance")
plt.title("Explained Variance for Each k Value")
plt.show()

modelo_v1 = KMeans(n_clusters = 8)
modelo_v1.fit(pca)

labels = modelo_v1.labels_
print('Silhouette Score for K = 8:')
print(silhouette_score(pca, labels, metric = 'euclidean'))


modelo_v2 = KMeans(n_clusters = 9)
modelo_v2.fit(pca)


labels = modelo_v2.labels_
print('Silhouette Score for K = 9:')
print(silhouette_score(pca, labels, metric = 'euclidean'))


modelo_v2 = KMeans(n_clusters = 10)
modelo_v2.fit(pca)


labels = modelo_v2.labels_
print('Silhouette Score for K = 10:')
print(silhouette_score(pca, labels, metric = 'euclidean'))


names = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']


cluster_map = pd.DataFrame(dataset_sample, columns=names)
cluster_map["Global_active_power"] = pd.to_numeric(cluster_map["Global_active_power"], errors="coerce")
cluster_map["cluster"] = modelo_v1.labels_
print("Cluster Map (sample):")

print("Average Global Active Power per Cluster (sample):")
print(cluster_map.groupby("cluster")["Global_active_power"].mean())