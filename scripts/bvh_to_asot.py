#!/usr/bin/env python3
"""
BVH to ASOT Feature Converter

BVH 모션캡처 데이터를 ASOT 모델의 입력 형식(.npy)으로 변환합니다.
BVH 파일의 각 프레임별 관절 회전/위치 데이터를 특징 벡터로 사용합니다.

Usage:
    python bvh_to_asot.py --input_dir ../rawdata --output_dir ../data/CPR
"""

import os
import argparse
import numpy as np
from pathlib import Path


def parse_bvh(bvh_path: str) -> dict:
    """
    BVH 파일을 파싱하여 계층 구조와 모션 데이터를 추출합니다.
    
    Args:
        bvh_path: BVH 파일 경로
        
    Returns:
        dict: {
            'hierarchy': 조인트 계층 구조 정보,
            'motion': 프레임별 모션 데이터 (n_frames, n_channels),
            'frame_time': 프레임 간격,
            'n_frames': 총 프레임 수,
            'joint_names': 관절 이름 리스트,
            'channel_info': 각 관절의 채널 정보
        }
    """
    with open(bvh_path, 'r') as f:
        lines = f.readlines()
    
    # Find MOTION section
    motion_idx = None
    for i, line in enumerate(lines):
        if line.strip() == 'MOTION':
            motion_idx = i
            break
    
    if motion_idx is None:
        raise ValueError(f"MOTION section not found in {bvh_path}")
    
    # Parse hierarchy section for joint names
    joint_names = []
    channel_info = []
    
    for line in lines[:motion_idx]:
        line = line.strip()
        if line.startswith('ROOT') or line.startswith('JOINT'):
            parts = line.split()
            joint_names.append(parts[1])
        elif line.startswith('CHANNELS'):
            parts = line.split()
            n_channels = int(parts[1])
            channels = parts[2:2+n_channels]
            channel_info.append({
                'joint': joint_names[-1] if joint_names else 'unknown',
                'n_channels': n_channels,
                'channels': channels
            })
    
    # Parse MOTION section
    n_frames = int(lines[motion_idx + 1].split(':')[1].strip())
    frame_time = float(lines[motion_idx + 2].split(':')[1].strip())
    
    # Parse motion data
    motion_data = []
    for line in lines[motion_idx + 3:]:
        line = line.strip()
        if line:
            values = [float(v) for v in line.split()]
            motion_data.append(values)
    
    motion_data = np.array(motion_data)
    
    return {
        'motion': motion_data,
        'frame_time': frame_time,
        'n_frames': n_frames,
        'joint_names': joint_names,
        'channel_info': channel_info,
        'fps': 1.0 / frame_time
    }


def extract_features(bvh_data: dict, feature_type: str = 'raw') -> np.ndarray:
    """
    BVH 모션 데이터에서 특징 벡터를 추출합니다.
    
    Args:
        bvh_data: parse_bvh()의 출력
        feature_type: 특징 추출 방식
            - 'raw': 원본 모션 데이터 그대로 사용
            - 'normalized': 정규화된 특징
            - 'velocity': 속도 기반 특징 추가
            
    Returns:
        np.ndarray: (n_frames, feature_dim) 형태의 특징 배열
    """
    motion = bvh_data['motion']
    
    if feature_type == 'raw':
        features = motion
        
    elif feature_type == 'normalized':
        # Z-score normalization per channel
        mean = np.mean(motion, axis=0, keepdims=True)
        std = np.std(motion, axis=0, keepdims=True)
        std[std < 1e-8] = 1  # 0으로 나누기 방지
        features = (motion - mean) / std
        
    elif feature_type == 'velocity':
        # 원본 + 속도 특징
        velocity = np.zeros_like(motion)
        velocity[1:] = motion[1:] - motion[:-1]
        
        # 정규화
        mean = np.mean(motion, axis=0, keepdims=True)
        std = np.std(motion, axis=0, keepdims=True)
        std[std < 1e-8] = 1
        norm_motion = (motion - mean) / std
        
        v_mean = np.mean(velocity, axis=0, keepdims=True)
        v_std = np.std(velocity, axis=0, keepdims=True)
        v_std[v_std < 1e-8] = 1
        norm_velocity = (velocity - v_mean) / v_std
        
        features = np.concatenate([norm_motion, norm_velocity], axis=1)
        
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")
    
    return features.astype(np.float32)


def downsample_features(features: np.ndarray, target_fps: float, source_fps: float) -> np.ndarray:
    """
    특징 벡터를 다운샘플링합니다.
    
    Args:
        features: (n_frames, feature_dim) 특징 배열
        target_fps: 목표 FPS (예: 30)
        source_fps: 원본 FPS (예: 120)
        
    Returns:
        다운샘플링된 특징 배열
    """
    if target_fps >= source_fps:
        return features
    
    ratio = int(source_fps / target_fps)
    indices = np.arange(0, len(features), ratio)
    return features[indices]


def create_dummy_groundtruth(n_frames: int, output_path: str, action_name: str = 'action'):
    """
    ASOT 형식에 맞는 더미 ground truth 파일을 생성합니다.
    (비지도 학습이므로 실제 라벨은 필요 없지만, 파일 형식은 맞춰야 함)
    
    Args:
        n_frames: 프레임 수
        output_path: 출력 파일 경로
        action_name: 기본 액션 이름
    """
    with open(output_path, 'w') as f:
        for _ in range(n_frames):
            f.write(f"{action_name}\n")


def create_mapping_file(output_path: str, action_names: list = None):
    """
    액션 클래스 매핑 파일을 생성합니다.
    
    Args:
        output_path: 출력 파일 경로
        action_names: 액션 이름 리스트 (None이면 기본값 사용)
    """
    if action_names is None:
        # CPR 기본 액션 (예시 - 실제 분석 후 수정 필요)
        action_names = [
            'compression',      # 가슴 압박
            'ventilation',      # 인공호흡
            'check_response',   # 반응 확인
            'call_help',        # 도움 요청
            'check_breathing',  # 호흡 확인
            'position',         # 자세 잡기
            'idle',             # 대기/휴식
            'other'             # 기타
        ]
    
    with open(output_path, 'w') as f:
        for i, name in enumerate(action_names):
            f.write(f"{i} {name}\n")


def process_bvh_files(input_dir: str, output_dir: str, 
                      feature_type: str = 'normalized',
                      target_fps: float = 30.0):
    """
    디렉토리 내의 모든 BVH 파일을 ASOT 형식으로 변환합니다.
    
    Args:
        input_dir: BVH 파일들이 있는 디렉토리
        output_dir: 출력 디렉토리 (ASOT 데이터 구조로 생성됨)
        feature_type: 특징 추출 방식
        target_fps: 목표 FPS (다운샘플링용)
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # ASOT 디렉토리 구조 생성
    (output_path / 'features').mkdir(parents=True, exist_ok=True)
    (output_path / 'groundTruth').mkdir(parents=True, exist_ok=True)
    (output_path / 'mapping').mkdir(parents=True, exist_ok=True)
    
    # BVH 파일 처리
    bvh_files = list(input_path.glob('*.bvh'))
    
    if not bvh_files:
        print(f"No BVH files found in {input_dir}")
        return
    
    print(f"Found {len(bvh_files)} BVH files")
    print(f"Feature type: {feature_type}")
    print(f"Target FPS: {target_fps}")
    print("-" * 50)
    
    for bvh_file in bvh_files:
        print(f"\nProcessing: {bvh_file.name}")
        
        # BVH 파싱
        bvh_data = parse_bvh(str(bvh_file))
        print(f"  - Original FPS: {bvh_data['fps']:.2f}")
        print(f"  - Original frames: {bvh_data['n_frames']}")
        print(f"  - Channels per frame: {bvh_data['motion'].shape[1]}")
        print(f"  - Joints: {len(bvh_data['joint_names'])}")
        
        # 특징 추출
        features = extract_features(bvh_data, feature_type)
        
        # 다운샘플링
        features = downsample_features(features, target_fps, bvh_data['fps'])
        print(f"  - After downsampling: {features.shape[0]} frames")
        print(f"  - Feature dimension: {features.shape[1]}")
        
        # 파일명 (확장자 제외)
        video_name = bvh_file.stem
        
        # 특징 저장 (.npy)
        feature_path = output_path / 'features' / f"{video_name}.npy"
        np.save(str(feature_path), features)
        print(f"  - Saved features to: {feature_path}")
        
        # 더미 Ground Truth 생성
        gt_path = output_path / 'groundTruth' / video_name
        create_dummy_groundtruth(features.shape[0], str(gt_path))
        print(f"  - Saved ground truth to: {gt_path}")
    
    # 매핑 파일 생성
    mapping_path = output_path / 'mapping' / 'mapping.txt'
    create_mapping_file(str(mapping_path))
    print(f"\nCreated mapping file: {mapping_path}")
    
    print("\n" + "=" * 50)
    print("Conversion complete!")
    print(f"Output directory: {output_path}")
    print("\nASOT data structure created:")
    print(f"  {output_path}/")
    print(f"  ├── features/      # {len(bvh_files)} .npy files")
    print(f"  ├── groundTruth/   # {len(bvh_files)} label files")
    print(f"  └── mapping/       # mapping.txt")


def main():
    parser = argparse.ArgumentParser(
        description='Convert BVH motion capture files to ASOT feature format'
    )
    parser.add_argument(
        '--input_dir', '-i',
        type=str,
        default='../rawdata',
        help='Directory containing BVH files'
    )
    parser.add_argument(
        '--output_dir', '-o',
        type=str,
        default='../data/CPR',
        help='Output directory for ASOT data structure'
    )
    parser.add_argument(
        '--feature_type', '-f',
        type=str,
        choices=['raw', 'normalized', 'velocity'],
        default='normalized',
        help='Feature extraction method (default: normalized)'
    )
    parser.add_argument(
        '--target_fps',
        type=float,
        default=30.0,
        help='Target FPS for downsampling (default: 30)'
    )
    
    args = parser.parse_args()
    
    process_bvh_files(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        feature_type=args.feature_type,
        target_fps=args.target_fps
    )


if __name__ == '__main__':
    main()
