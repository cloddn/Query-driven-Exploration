# Dynamic Segment Adjustment 구현 계획

## 개요

사용자 질문의 **의도**를 파악하여 클러스터 기반 세그먼트의 **시작/끝을 동적으로 조절**

```
질문: "가슴 압박 시작할 때 손 위치"
       ↓
기본 세그먼트: 17.4s - 22.8s (5.4초)
       ↓
조절 후: 17.4s - 19.0s (1.6초) ← "시작" 부분만
```

---

## 시스템 구조

```
┌─────────────────────────────────────────────────────────────────┐
│                Dynamic Segment Adjustment                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐                                               │
│  │  User Query  │                                               │
│  │  "시작할 때" │                                               │
│  └──────┬───────┘                                               │
│         │                                                        │
│         ▼                                                        │
│  ┌──────────────┐    ┌──────────────┐                           │
│  │   Intent     │    │   Temporal   │                           │
│  │   Parser     │ -> │   Keywords   │                           │
│  └──────────────┘    └──────────────┘                           │
│                             │                                    │
│         ┌───────────────────┼───────────────────┐               │
│         ▼                   ▼                   ▼               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │    START     │  │    MIDDLE    │  │     END      │          │
│  │   앞 30%     │  │   중간 40%   │  │   뒤 30%     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│                             │                                    │
│                             ▼                                    │
│                    ┌──────────────┐                             │
│                    │   Adjusted   │                             │
│                    │   Segment    │                             │
│                    └──────────────┘                             │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 구현 단계

### Step 1: Temporal Intent 정의

```python
TEMPORAL_INTENTS = {
    "START": {
        "keywords": ["시작", "처음", "시작할 때", "시작하는", "beginning", "start", "initial"],
        "position": "front",
        "ratio": 0.3  # 앞 30%
    },
    "END": {
        "keywords": ["끝", "마지막", "끝날 때", "마무리", "end", "final", "finish"],
        "position": "back",
        "ratio": 0.3  # 뒤 30%
    },
    "MIDDLE": {
        "keywords": ["중간", "하는 동안", "진행", "middle", "during"],
        "position": "center",
        "ratio": 0.4  # 중간 40%
    },
    "BEFORE": {
        "keywords": ["전에", "이전", "직전", "준비", "before", "preparation"],
        "position": "previous_segment",
        "context_seconds": 3
    },
    "AFTER": {
        "keywords": ["후에", "이후", "직후", "다음", "after", "next"],
        "position": "next_segment",
        "context_seconds": 3
    },
    "TRANSITION": {
        "keywords": ["전환", "넘어갈 때", "바뀔 때", "transition"],
        "position": "boundary",
        "context_seconds": 2
    },
    "FULL": {
        "keywords": ["전체", "처음부터 끝까지", "다", "all", "entire", "whole"],
        "position": "full",
        "ratio": 1.0
    }
}
```

### Step 2: Intent Parser

```python
class IntentParser:
    def __init__(self):
        self.intents = TEMPORAL_INTENTS
    
    def parse(self, query: str) -> dict:
        """
        질문에서 Temporal Intent 추출
        
        Returns:
            {
                "intent": "START" | "END" | "MIDDLE" | ...,
                "confidence": 0.0 - 1.0,
                "keywords_found": ["시작", ...]
            }
        """
        query_lower = query.lower()
        
        for intent_name, intent_info in self.intents.items():
            keywords_found = [
                kw for kw in intent_info["keywords"] 
                if kw in query_lower
            ]
            
            if keywords_found:
                return {
                    "intent": intent_name,
                    "confidence": len(keywords_found) / len(intent_info["keywords"]),
                    "keywords_found": keywords_found,
                    "config": intent_info
                }
        
        # 기본값: 전체 재생
        return {
            "intent": "FULL",
            "confidence": 0.5,
            "keywords_found": [],
            "config": self.intents["FULL"]
        }
```

### Step 3: Segment Adjuster

```python
class SegmentAdjuster:
    def __init__(self, segments: list):
        self.segments = segments  # 시간순 정렬된 세그먼트 리스트
    
    def adjust(self, segment: dict, intent: dict) -> tuple:
        """
        Intent에 따라 세그먼트 시간 조절
        
        Args:
            segment: {"start": 17.4, "end": 22.8, "cluster": 6, ...}
            intent: IntentParser의 결과
        
        Returns:
            (adjusted_start, adjusted_end)
        """
        config = intent["config"]
        start = segment["start"]
        end = segment["end"]
        duration = end - start
        
        position = config["position"]
        
        if position == "front":
            # 앞 부분만
            ratio = config["ratio"]
            return (start, start + duration * ratio)
        
        elif position == "back":
            # 뒷 부분만
            ratio = config["ratio"]
            return (end - duration * ratio, end)
        
        elif position == "center":
            # 중간 부분
            ratio = config["ratio"]
            margin = (1 - ratio) / 2
            return (start + duration * margin, end - duration * margin)
        
        elif position == "previous_segment":
            # 이전 세그먼트
            prev = self._get_previous_segment(segment)
            if prev:
                ctx = config.get("context_seconds", 3)
                return (max(prev["start"], prev["end"] - ctx), prev["end"])
            return (start, start)  # 이전 없으면 빈 구간
        
        elif position == "next_segment":
            # 다음 세그먼트
            next_seg = self._get_next_segment(segment)
            if next_seg:
                ctx = config.get("context_seconds", 3)
                return (next_seg["start"], min(next_seg["end"], next_seg["start"] + ctx))
            return (end, end)  # 다음 없으면 빈 구간
        
        elif position == "boundary":
            # 경계 구간 (앞뒤 세그먼트와의 전환점)
            ctx = config.get("context_seconds", 2)
            return (start - ctx, start + ctx)
        
        else:  # "full"
            return (start, end)
    
    def _get_previous_segment(self, segment):
        idx = self._find_segment_index(segment)
        if idx > 0:
            return self.segments[idx - 1]
        return None
    
    def _get_next_segment(self, segment):
        idx = self._find_segment_index(segment)
        if idx < len(self.segments) - 1:
            return self.segments[idx + 1]
        return None
    
    def _find_segment_index(self, segment):
        for i, seg in enumerate(self.segments):
            if seg["id"] == segment["id"]:
                return i
        return -1
```

### Step 4: 통합 모듈

```python
class DynamicSegmentRetriever:
    def __init__(self, segments: list):
        self.segments = segments
        self.parser = IntentParser()
        self.adjuster = SegmentAdjuster(segments)
    
    def retrieve(self, query: str, target_cluster: int) -> dict:
        """
        질문과 타겟 클러스터로 최적의 구간 반환
        
        Args:
            query: "가슴 압박 시작할 때 손 위치"
            target_cluster: 6
        
        Returns:
            {
                "original_segment": {...},
                "adjusted_time": (17.4, 19.0),
                "intent": "START",
                "explanation": "시작 부분만 재생합니다"
            }
        """
        # 1. Intent 파싱
        intent = self.parser.parse(query)
        
        # 2. 타겟 클러스터의 첫 번째 세그먼트 찾기
        target_segments = [s for s in self.segments if s["cluster"] == target_cluster]
        if not target_segments:
            return None
        
        segment = target_segments[0]  # 첫 번째 또는 가장 긴 것 선택 가능
        
        # 3. 시간 조절
        adjusted_time = self.adjuster.adjust(segment, intent)
        
        # 4. 결과 구성
        return {
            "original_segment": segment,
            "adjusted_time": adjusted_time,
            "adjusted_duration": adjusted_time[1] - adjusted_time[0],
            "intent": intent["intent"],
            "confidence": intent["confidence"],
            "explanation": self._generate_explanation(intent)
        }
    
    def _generate_explanation(self, intent):
        explanations = {
            "START": "시작 부분만 재생합니다",
            "END": "마지막 부분만 재생합니다",
            "MIDDLE": "중간 부분을 재생합니다",
            "BEFORE": "이전 동작을 재생합니다",
            "AFTER": "다음 동작을 재생합니다",
            "TRANSITION": "전환 구간을 재생합니다",
            "FULL": "전체 구간을 재생합니다"
        }
        return explanations.get(intent["intent"], "재생합니다")
```

---

## 사용 예시

```python
# 초기화
retriever = DynamicSegmentRetriever(segments)

# 질문 1: 시작 부분
result = retriever.retrieve("가슴 압박 시작할 때 손 위치", target_cluster=6)
# → adjusted_time: (17.4, 19.0), intent: "START"

# 질문 2: 끝 부분
result = retriever.retrieve("가슴 압박 끝날 때 자세", target_cluster=6)
# → adjusted_time: (21.2, 22.8), intent: "END"

# 질문 3: 전체
result = retriever.retrieve("가슴 압박 전체 보여줘", target_cluster=6)
# → adjusted_time: (17.4, 22.8), intent: "FULL"

# 질문 4: 이전 동작
result = retriever.retrieve("가슴 압박 전에 뭐 해?", target_cluster=6)
# → adjusted_time: (14.4, 17.4), intent: "BEFORE"
```

---

## 테스트 케이스

| 질문 | Intent | 조절 결과 |
|------|--------|----------|
| "시작할 때 손 위치" | START | 앞 30% |
| "끝날 때 자세" | END | 뒤 30% |
| "하는 동안 팔 각도" | MIDDLE | 중간 40% |
| "전에 뭐 해?" | BEFORE | 이전 세그먼트 |
| "다음에 뭐 해?" | AFTER | 다음 세그먼트 |
| "전환할 때" | TRANSITION | 경계 ±2초 |
| "전체 보여줘" | FULL | 100% |
| "어떻게 해?" | FULL (기본) | 100% |

---

## 확장 가능성

### 1. LLM 기반 Intent 파싱
```python
def parse_with_llm(query):
    prompt = f"""
    질문: {query}
    
    이 질문은 동작의 어느 부분을 물어보고 있나요?
    - START: 시작 부분
    - END: 끝 부분
    - MIDDLE: 중간 부분
    - BEFORE: 이전 동작
    - AFTER: 다음 동작
    - FULL: 전체
    """
    return llm_call(prompt)
```

### 2. 동적 비율 조절
```python
# 짧은 세그먼트는 더 많은 비율 사용
if segment["duration"] < 3:
    ratio = 0.5  # 50%
else:
    ratio = 0.3  # 30%
```

### 3. 다중 세그먼트 반환
```python
# "가슴 압박 시작할 때마다 보여줘"
# → 모든 Cluster 6 세그먼트의 시작 부분들 반환
```

---

## 파일 구조

```
scripts/
├── dynamic_segment.py      # 메인 모듈
├── intent_parser.py        # Intent 파싱
├── segment_adjuster.py     # 시간 조절
└── tests/
    └── test_dynamic.py     # 테스트 케이스
```

---

## 다음 단계

1. [x] Intent 키워드 정의
2. [ ] IntentParser 구현
3. [ ] SegmentAdjuster 구현
4. [ ] DynamicSegmentRetriever 통합
5. [ ] 테스트 케이스 작성
6. [ ] LLM 기반 파싱 확장 (옵션)
