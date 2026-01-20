#!/usr/bin/env python3
"""
ASOT 간단 테스트 - BVH 데이터로 비지도 액션 세그멘테이션
GT 없이 동작 패턴을 자동으로 찾아 세그먼트로 나눕니다.
"""

import numpy as np
import sys
sys.path.insert(0, '../action_seg_ot/src')

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# 데이터 로드
print("Loading features...")
features_front = np.load('../data/CPR/features/CPR_frontview.npy')
features_side = np.load('../data/CPR/features/CPR_sideview.npy')

print(f"Frontview shape: {features_front.shape}")  # (frames, 156)
print(f"Sideview shape: {features_side.shape}")

# 간단한 클러스터링으로 세그멘테이션
print("\nRunning KMeans clustering...")
n_clusters = 8  # 예상되는 액션 종류 수

# Frontview 클러스터링
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
labels_front = kmeans.fit_predict(features_front)

print(f"\nFrontview segmentation complete!")
print(f"Unique clusters: {np.unique(labels_front)}")

# 세그먼트 변화 지점 찾기
segment_changes = np.where(np.diff(labels_front) != 0)[0] + 1
print(f"Number of segment boundaries: {len(segment_changes)}")

# 결과 시각화
fig, axes = plt.subplots(2, 1, figsize=(15, 6))

# 클러스터 라벨
axes[0].plot(labels_front, linewidth=0.5)
axes[0].set_title('Predicted Action Segments (Frontview)')
axes[0].set_xlabel('Frame')
axes[0].set_ylabel('Cluster ID')

# 클러스터 분포
unique, counts = np.unique(labels_front, return_counts=True)
axes[1].bar(unique, counts)
axes[1].set_title('Cluster Distribution')
axes[1].set_xlabel('Cluster ID')
axes[1].set_ylabel('Frame Count')

plt.tight_layout()
plt.savefig('../data/CPR/segmentation_result.png', dpi=150)
print(f"\nVisualization saved to: ../data/CPR/segmentation_result.png")

# 세그먼트 정보 저장
np.save('../data/CPR/predicted_segments_front.npy', labels_front)
print(f"Segments saved to: ../data/CPR/predicted_segments_front.npy")

# 세그먼트 요약
print("\n" + "="*50)
print("SEGMENTATION SUMMARY")
print("="*50)
for cluster_id in unique:
    count = counts[cluster_id]
    percentage = count / len(labels_front) * 100
    print(f"Cluster {cluster_id}: {count:5d} frames ({percentage:5.1f}%)")

print(f"\nTotal frames: {len(labels_front)}")
print(f"Total segments: {len(segment_changes) + 1}")
