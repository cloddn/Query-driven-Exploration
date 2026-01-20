#!/usr/bin/env python3
"""
클러스터별 비디오 구간 추출
각 클러스터의 대표 구간을 원본 영상에서 추출합니다.
"""

import numpy as np
import subprocess
import os

# 설정
VIDEO_PATH = "../rawdata/CPR_frontview.mp4"
OUTPUT_DIR = "../data/CPR/video_clips"
FPS = 30  # 다운샘플링 후 FPS

# 출력 폴더 생성
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 데이터 로드
print("Loading data...")
features = np.load('../data/CPR/features/CPR_frontview.npy')
labels = np.load('../data/CPR/segments_k8.npy')

print(f"Total frames: {len(labels)}")
print(f"Clusters: {np.unique(labels)}")

# 세그먼트 경계 찾기
changes = np.where(np.diff(labels) != 0)[0] + 1
boundaries = [0] + list(changes) + [len(labels)]

segments = []
for i in range(len(boundaries) - 1):
    start = boundaries[i]
    end = boundaries[i + 1] - 1
    cluster = labels[start]
    duration = (end - start + 1) / FPS
    
    segments.append({
        'id': i + 1,
        'cluster': cluster,
        'start_frame': start,
        'end_frame': end,
        'time_start': start / FPS,
        'time_end': end / FPS,
        'duration': duration
    })

# 각 클러스터별 가장 긴 세그먼트 추출
print("\n" + "="*60)
print("Extracting video clips for each cluster...")
print("="*60)

for cluster_id in range(8):
    # 해당 클러스터의 세그먼트들
    cluster_segments = [s for s in segments if s['cluster'] == cluster_id]
    
    if not cluster_segments:
        continue
    
    # 가장 긴 세그먼트 선택
    longest = max(cluster_segments, key=lambda x: x['duration'])
    
    # 출력 파일명
    output_file = f"{OUTPUT_DIR}/cluster_{cluster_id}.mp4"
    
    # ffmpeg로 추출
    cmd = [
        "ffmpeg", "-y",
        "-i", VIDEO_PATH,
        "-ss", str(longest['time_start']),
        "-t", str(min(longest['duration'] + 0.5, 10)),  # 최대 10초
        "-c:v", "libx264",
        "-c:a", "aac",
        output_file
    ]
    
    print(f"\nCluster {cluster_id}:")
    print(f"  Time: {longest['time_start']:.1f}s - {longest['time_end']:.1f}s")
    print(f"  Duration: {longest['duration']:.1f}s")
    print(f"  Output: {output_file}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"  ✅ Extracted successfully")
    else:
        print(f"  ❌ Error: {result.stderr[:100]}")

print("\n" + "="*60)
print(f"Video clips saved in: {OUTPUT_DIR}/")
print("="*60)

# 클러스터 정보 저장
print("\n클러스터별 영상 정보:")
for cluster_id in range(8):
    cluster_segments = [s for s in segments if s['cluster'] == cluster_id]
    total_time = sum(s['duration'] for s in cluster_segments)
    print(f"  Cluster {cluster_id}: {len(cluster_segments)} segments, {total_time:.1f}s total")
