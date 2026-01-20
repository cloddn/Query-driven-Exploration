# Query-driven Video Exploration System

## 프로젝트 개요

사용자의 자연어 질문에 기반하여 CPR 교육 영상에서 **정확한 구간**을 찾아 재생하는 시스템

### 핵심 목표
- "가슴 압박할 때 손 위치는?" → 해당 구간만 정확히 재생
- 기존 Keyword Matching보다 **정밀하고 맥락 있는** 검색

---

## 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────────────┐
│                    Query-driven Exploration                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   Raw Data   │    │   Feature    │    │   Segment    │       │
│  │   (BVH/MP4)  │ -> │  Extraction  │ -> │   Creation   │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│                                                 │                │
│                                                 ▼                │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │    Speech    │    │     VLM      │    │   Segment    │       │
│  │  Transcript  │ -> │ Description  │ -> │   Metadata   │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│                                                 │                │
│                                                 ▼                │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │  User Query  │ -> │     LLM      │ -> │   Video      │       │
│  │              │    │  Retrieval   │    │   Playback   │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 구현 단계

### Phase 1: Motion Feature Extraction ✅ (완료)
BVH 모션캡처 데이터에서 특징 벡터 추출

**입력**: `rawdata/CPR_frontview.bvh`
**출력**: `data/CPR/features/CPR_frontview.npy` (5887 frames × 156 dims)

```python
# scripts/bvh_to_asot.py
python bvh_to_asot.py --input_dir ../rawdata --output_dir ../data/CPR
```

### Phase 2: Action Segmentation ✅ (완료)
클러스터링 기반 동작 분할

**방법**: KMeans (k=8 or k=15)
**출력**: 
- `data/CPR/segments_k8.npy`
- `data/CPR/timeline_k8.csv`

```python
# scripts/segmentation_analysis.py
python segmentation_analysis.py
```

**결과 (k=8)**:
| Cluster | 프레임 수 | 추정 동작 |
|---------|----------|----------|
| 6 | 1549 (26%) | 가슴 압박 |
| 2 | 925 (16%) | 준비/전환 |
| 7 | 917 (16%) | 휴식/대기 |
| 3 | 706 (12%) | 인공호흡 |

### Phase 3: Video Clip Extraction ✅ (완료)
각 클러스터별 대표 영상 구간 추출

**출력**: `data/CPR/video_clips/cluster_*.mp4`

```python
# scripts/extract_cluster_clips.py
python extract_cluster_clips.py
```

### Phase 4: Speech-Action Alignment 🔲 (TODO)
음성과 동작의 시간 정렬

```python
# 예정: scripts/speech_alignment.py

# 1. 음성 → 텍스트 (Whisper)
transcript = whisper_transcribe("rawdata/CPR_frontview.mp3")

# 2. 시간 기반 정렬
for segment in segments:
    speech_in_segment = find_speech(transcript, segment.time)
    segment.speech = speech_in_segment
```

### Phase 5: VLM Motion Description 🔲 (TODO)
VLM으로 각 구간의 동작 설명 생성

```python
# 예정: scripts/vlm_description.py

for segment in segments:
    frames = extract_frames(video, segment.time, n=3)
    description = vlm_call(frames, "이 사람이 무엇을 하고 있나요?")
    segment.motion_description = description
```

### Phase 6: LLM-based Retrieval 🔲 (TODO)
사용자 질문 → 관련 구간 검색

```python
# 예정: scripts/query_retrieval.py

def retrieve(query, segments):
    prompt = f"""
    사용자 질문: {query}
    
    가능한 구간들:
    {[s.full_description for s in segments]}
    
    가장 관련 있는 구간의 ID를 반환하세요.
    """
    result = llm_call(prompt)
    return segments[result.id]
```

### Phase 7: Dynamic Segment Adjustment 🔲 (TODO)
질문 의도에 따라 구간 앞뒤 조절

```python
def adjust_segment(segment, query):
    if "시작" in query:
        return (segment.start, segment.start + 2)  # 앞 2초
    elif "끝" in query:
        return (segment.end - 2, segment.end)  # 뒤 2초
    elif "전에" in query:
        return get_previous_segment(segment)
    else:
        return segment.time
```

---

## 데이터 구조

### 최종 Segment 스키마

```python
segment = {
    "id": 1,
    "time": {
        "start": 17.4,
        "end": 22.8,
        "duration": 5.4
    },
    "cluster": 6,
    
    # Speech (음성 기반)
    "speech": "가슴을 30번 압박합니다",
    
    # Motion (VLM 생성)
    "motion_description": "사람이 무릎을 꿇고 양팔을 펴서 
                          가슴 위를 반복적으로 누르고 있음",
    
    # Combined (검색용)
    "full_description": "가슴을 30번 압박합니다. 
                        사람이 무릎을 꿇고 양팔을 펴서 
                        가슴 위를 반복적으로 누르고 있음",
    
    # 메타데이터
    "video_path": "data/CPR/video_clips/cluster_6.mp4",
    "frame_range": (522, 684)
}
```

---

## 비교군 설정 (실험)

| 방법 | 설명 | 예상 결과 |
|------|------|----------|
| **Full Video** | 전체 영상 제공 | 196초 (기준선) |
| **Keyword Matching** | 키워드 검색 | 50초+ (과도함) |
| **Ours (Proposed)** | Action Seg + LLM | 5초 (정확함) |

### 평가 메트릭
- **구간 정확도**: 정답 구간 포함 여부
- **구간 길이**: 짧을수록 좋음
- **사용자 만족도**: 원하는 정보 찾았는지

---

## 파일 구조

```
Query-driven Exploration/
├── rawdata/
│   ├── CPR_frontview.bvh      # 모션캡처 원본
│   ├── CPR_frontview.mp4      # 영상 원본
│   └── CPR_frontview.mp3      # 음성 원본
├── data/
│   └── CPR/
│       ├── features/
│       │   └── CPR_frontview.npy   # 모션 특징
│       ├── video_clips/
│       │   └── cluster_*.mp4       # 클러스터별 영상
│       ├── segments_k8.npy         # 세그먼트 라벨
│       ├── timeline_k8.csv         # 시간순 타임라인
│       └── why_k8_k15_best.png     # k 분석 결과
├── scripts/
│   ├── bvh_to_asot.py              # BVH → 특징 변환
│   ├── segmentation_analysis.py    # 클러스터 분석
│   ├── extract_cluster_clips.py    # 영상 구간 추출
│   ├── speech_alignment.py         # (TODO) 음성 정렬
│   ├── vlm_description.py          # (TODO) VLM 설명
│   └── query_retrieval.py          # (TODO) LLM 검색
└── README.md
```

---

## 다음 단계 (TODO)

1. [ ] Speech-Action Alignment 구현
2. [ ] VLM Motion Description 생성
3. [ ] LLM Retrieval 시스템 구축
4. [ ] 동적 구간 조절 로직
5. [ ] 사용자 인터페이스 (웹/CLI)
6. [ ] 비교 실험 및 평가

---

## 기술 스택

- **언어**: Python 3.12
- **Motion Processing**: NumPy, scikit-learn
- **Video**: FFmpeg, OpenCV
- **Speech**: Whisper (예정)
- **VLM**: GPT-4V / Gemini Vision (예정)
- **LLM**: GPT-4 / Claude (예정)
