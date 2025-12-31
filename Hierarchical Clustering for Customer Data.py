# ----------------------------------------
# Customer Segmentation using Hierarchical Clustering
# ----------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler

sns.set(style="whitegrid", palette="Set2")

# ----------------------------------------
# 1. Create Synthetic Customer Dataset
# ----------------------------------------

np.random.seed(42)  # for reproducibility

n_customers = 100

# Generate synthetic data for customers
ages = np.random.randint(18, 65, size=n_customers)                     # 18–64
incomes = np.random.randint(20000, 120000, size=n_customers)           # yearly income
spending_scores = np.random.randint(1, 100, size=n_customers)          # 1–100

data = pd.DataFrame({
    "Age": ages,
    "Income": incomes,
    "SpendingScore": spending_scores
})

print("First 10 Customers:\n", data.head(10))


# ----------------------------------------
# 2. Exploratory Data Analysis (EDA)
# ----------------------------------------

print("\nSummary Statistics:\n", data.describe())

# Histograms
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
sns.histplot(data["Age"], bins=10, kde=True)
plt.title("Age Distribution")

plt.subplot(1, 3, 2)
sns.histplot(data["Income"], bins=10, kde=True)
plt.title("Income Distribution")

plt.subplot(1, 3, 3)
sns.histplot(data["SpendingScore"], bins=10, kde=True)
plt.title("Spending Score Distribution")

plt.tight_layout()
plt.show()

# Pairplot to see relationships
sns.pairplot(data)
plt.suptitle("Pairplot of Customer Features", y=1.02)
plt.show()


# ----------------------------------------
# 3. Data Preprocessing (Scaling)
# ----------------------------------------

features = ["Age", "Income", "SpendingScore"]

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data[features])

scaled_df = pd.DataFrame(scaled_data, columns=features)
print("\nScaled Data (first 5 rows):\n", scaled_df.head())


# ----------------------------------------
# 4. Hierarchical Clustering & Dendrogram
# ----------------------------------------

# Perform hierarchical clustering using Ward linkage
Z = linkage(scaled_data, method="ward")

plt.figure(figsize=(12, 5))
dendrogram(Z, leaf_rotation=90)
plt.title("Dendrogram of Customers")
plt.xlabel("Customer Index")
plt.ylabel("Distance")
plt.show()

# ----------------------------------------
# 5. Form Clusters
# ----------------------------------------

# Choose number of clusters (e.g., 3) based on dendrogram
n_clusters = 3
data["Cluster"] = fcluster(Z, n_clusters, criterion="maxclust")

print("\nCluster Labels (first 10 customers):\n", data.head(10))

# ----------------------------------------
# 6. Visualize Clusters (Income vs SpendingScore)
# ----------------------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(
    x="Income", y="SpendingScore",
    hue="Cluster", data=data,
    palette="Set1", s=80
)
plt.title("Customer Segments (Hierarchical Clustering)")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend(title="Cluster")
plt.show()


# ----------------------------------------
# 7. Analyze Clusters
# ----------------------------------------

cluster_summary = data.groupby("Cluster")[["Age", "Income", "SpendingScore"]].mean()
print("\nCluster Summary (Mean values):\n", cluster_summary)

# Optional: count of customers per cluster
cluster_counts = data["Cluster"].value_counts().sort_index()
print("\nNumber of customers in each cluster:\n", cluster_counts)


# ----------------------------------------
# 8. Example Interpretation (print text)
# ----------------------------------------

for c in cluster_summary.index:
    avg_age = cluster_summary.loc[c, "Age"]
    avg_income = cluster_summary.loc[c, "Income"]
    avg_score = cluster_summary.loc[c, "SpendingScore"]

    print(f"\nCluster {c}:")
    print(f"  Average Age           : {avg_age:.1f}")
    print(f"  Average Income        : {avg_income:.1f}")
    print(f"  Average Spending Score: {avg_score:.1f}")

