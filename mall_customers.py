# -*- coding: utf-8 -*-
"""
Created on Thu Aug 28 14:45:53 2025

@author: Asus
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
from mpl_toolkits.mplot3d import Axes3D
 

df = pd.read_csv (r"E:\Profile projects\mall_customers\Mall_Customers.csv")

print(df.head())
print(df.info())
print(df.describe())


df.drop("CustomerID", axis = 1)

print(df.isnull().sum())

plt.figure(figsize = (6,4))
sns.histplot(df["Age"],bins = 20, kde = True, color = "blue")
plt.title("Age distribution")
plt.show()

plt.figure(figsize = (6,4))
sns.histplot(df["Annual Income (k$)"],bins = 20, kde = True, color = "blue")
plt.title("Annual Income distribution")
plt.show()

plt.figure(figsize = (6,4))
sns.histplot(df["Spending Score (1-100)"],bins = 20, kde = True, color = "blue")
plt.title("Spending Score distribution")
plt.show()

x = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
scaler= StandardScaler()
x_scaled = scaler.fit_transform(x)

print("before Scaling: \n", x.head())
print("\n after scaling", x_scaled[:5])

inertia = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(x_scaled)
    inertia.append(kmeans.inertia_)


plt.figure(figsize=(6,4))
plt.plot(K_range, inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.show()


for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(x_scaled)
    score = silhouette_score(x_scaled, labels)
    print(f"K={k} -> Silhouette Score: {score:.3f}")
    
kmeans = KMeans(n_clusters=5, random_state=42)
cluster_labels = kmeans.fit_predict(x_scaled)


df["Cluster"] = cluster_labels
print(df.head())

plt.figure(figsize=(8,6))
sns.scatterplot(
    x=df["Annual Income (k$)"],
    y=df["Spending Score (1-100)"],
    hue=df["Cluster"],palette="Set2",s=100)

plt.title("Customer Segments (Income vs Spending Score)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Cluster")
plt.show()  

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(
    df["Age"],
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],cmap="Set2",s=50)

ax.set_xlabel("Age")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score")
ax.set_title("3D Customer Segments")
plt.show()

df.groupby("Cluster")[["Age","Annual Income (k$)","Spending Score (1-100)"]].mean()


cluster_summary = df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].mean()
print(cluster_summary)




