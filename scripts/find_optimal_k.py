#!/usr/bin/env python3
"""
최적의 클러스터 수 찾기 - Elbow Method & Silhouette Score
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# 데이터 로드
print("Loading features...")
features = np.load('../data/CPR/features/CPR_frontview.npy')
print(f"Shape: {features.shape}")

# 테스트할 클러스터 수 범위
k_range = range(2, 16)

# 결과 저장
inertias = []  # Elbow method용
silhouettes = []  # Silhouette score용

print("\nFinding optimal number of clusters...")
print("-" * 40)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    
    inertias.append(kmeans.inertia_)
    sil_score = silhouette_score(features, labels)
    silhouettes.append(sil_score)
    
    print(f"k={k:2d}: Inertia={kmeans.inertia_:,.0f}, Silhouette={sil_score:.4f}")

# 최적 k 찾기 (Silhouette 최대값)
best_k = list(k_range)[np.argmax(silhouettes)]
print(f"\n✅ Best k by Silhouette Score: {best_k}")

# 시각화
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Elbow Method
axes[0].plot(list(k_range), inertias, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel('Number of Clusters (k)', fontsize=12)
axes[0].set_ylabel('Inertia (Within-cluster sum of squares)', fontsize=12)
axes[0].set_title('Elbow Method', fontsize=14)
axes[0].grid(True, alpha=0.3)

# Silhouette Score
axes[1].plot(list(k_range), silhouettes, 'go-', linewidth=2, markersize=8)
axes[1].axvline(x=best_k, color='r', linestyle='--', label=f'Best k={best_k}')
axes[1].set_xlabel('Number of Clusters (k)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('Silhouette Score (higher is better)', fontsize=14)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../data/CPR/optimal_k_analysis.png', dpi=150)
print(f"\nVisualization saved to: ../data/CPR/optimal_k_analysis.png")

# 최적 k로 세그멘테이션
print(f"\n" + "="*50)
print(f"Running segmentation with optimal k={best_k}")
print("="*50)

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = kmeans.fit_predict(features)

unique, counts = np.unique(labels, return_counts=True)
for cluster_id in unique:
    count = counts[cluster_id]
    percentage = count / len(labels) * 100
    print(f"Cluster {cluster_id}: {count:5d} frames ({percentage:5.1f}%)")

# 결과 저장
np.save(f'../data/CPR/predicted_segments_k{best_k}.npy', labels)
print(f"\nSegments saved with optimal k={best_k}")
