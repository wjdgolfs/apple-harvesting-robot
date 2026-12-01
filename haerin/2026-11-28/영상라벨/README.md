# 영상에서 사과마다 익음도·지름·무게 라벨 (11/30)

과수원 영상 5개에서 사과마다 윤곽을 그리고, 바로 옆에 "익음도 · 지름 · 무게" 라벨을 붙였습니다. 영상은 Pixabay 시험 영상 4개와 팀원이 직접 찍은 영상 1개입니다. 정지 사진(AmodalAppleSize RGB-D)은 넣지 않았습니다. 검출기는 [검출재학습](../검출재학습/README.md)의 v4 small과 v4 nano입니다.

## 처리 순서

1. **검출** (`detect_more.py`)
   - v4 small 검출에, v4 small 상자와 겹치지 않는(IoU < 0.3) v4 nano 검출을 더합니다.
   - [영상확인/track_apples.py](../영상확인/track_apples.py)의 추적 규칙을 그대로 써서 사과 번호를 다시 붙입니다.
   - nano에서만 나온 검출은 그 프레임 신뢰도가 0.45 이상이어야 남습니다.
2. **걸러내기** (다른 세션이 작성: `orchard_demo.py`, `refine_foreground.py`, `size_video.py`)
   - 신뢰도 0.45 이상이고, 최근 5프레임 중 3번 이상 확인된 검출만 남깁니다.
   - 신뢰도가 0.6 미만이면 작거나 오목한 모양을 뺍니다.
   - 흐린 배경(선명도 기준)을 뺍니다.
   - 가까운 사과는 COCO 검출(yolov8x-seg apple)로 한 번 더 확인합니다.
3. **0.5초 규칙** (`video_results.py`)
   - 영상 전체에서 15프레임 이상 남은 사과만 표시합니다.
   - 시험 구간에서 잘못 그린 윤곽은 중앙값 9프레임, 맞게 그린 윤곽은 72프레임 동안 이어졌습니다(`fp_audit.py`).
4. **윤곽** (`sam_outlines.py --batch`)
   - SAM 2.1 base가 프레임마다 모든 사과의 상자와 사과 안쪽 한 점을 받아 윤곽을 다시 그립니다. 그래서 앞을 가린 잎은 윤곽에서 빠집니다.
   - 사과 안 구멍(꼭지 자리, 반사광)만 메우고, 테두리를 가볍게 닫아 둥글게 다듬습니다.
   - SAM 윤곽이 원래 윤곽과 IoU 0.5 미만이면 원래 윤곽을 씁니다. 99.8%에서 SAM 윤곽을 썼습니다.
5. **값** (`video_results.py`): 새 윤곽 안의 색과 모양으로 계산합니다.
   - 익음도: 데모의 색 특징 부스팅 모델과 문턱(익음 ≥ 0.77, 미숙 < 0.54)을 그대로 씁니다.
   - 지름: 깊이 없이 색·모양으로 후지 지름을 추정합니다(`rgb_size_reference.py`, 후지 시험 오차 6.7 mm).
   - 무게: 그 지름을 후지 무게식(0.0037 × 지름^2.52)에 넣습니다.
   - 사과마다 지름은 중앙값, 익음도는 다수결로 하나로 고정합니다.
6. **라벨 영상** (`inline_labels_v2.py --videos`): 사과 옆에 작은 라벨을 붙이고, 라벨끼리와 사과를 가리지 않게 자리를 잡습니다.

## 시험 영상 4구간 결과 (정답 초안, 마스크 IoU 0.5)

| 단계 | 정밀도 | 재현율 | F1 | 잘못 그린 윤곽 |
|---|---:|---:|---:|---:|
| v4 small만 + 걸러내기 (다른 세션) | 98.0% | 57.4% | 0.724 | 18 |
| + v4 nano 검출 합치기 | 97.2% | 66.5% | 0.790 | 30 |
| **+ 0.5초 규칙 (최종)** | **99.6%** | **64.8%** | **0.785** | **4** |

- 0.5초 규칙은 시험 구간의 오검출을 보고 정했으므로, 시험 점수는 실제보다 좋게 나왔을 수 있습니다. 정답이 없는 팀원 영상에서는 잎을 사과로 잡은 1개와, 잠깐(1~4프레임) 나타난 조각들이 빠지는 것을 눈으로 확인했습니다.
- 정답은 Claude가 SAM 2로 만든 초안입니다([검출재학습](../검출재학습/README.md)). 그래서 SAM 윤곽이 경계를 얼마나 더 정확하게 따는지는 이 정답으로 재지 않았습니다.

## 영상별 결과 (`영상_결과요약.json`, 사과별 값은 `사과별_지름_예상무게_영상.csv`)

| 영상 | 길이 | 추적된 사과 | 프레임당 | 익음도 | 지름 중앙값 (범위) | 무게 중앙값 (범위) |
|---|---:|---:|---:|---|---|---|
| Pixabay 91515 | 3초 | 1 | 1 | 익음 | 81 mm | 243 g |
| Pixabay 126036 | 3초 | 33 | 20 | 미숙 33 | 54 mm (52~59) | 89 g (78~107) |
| Pixabay 47166 | 3초 | 1 | 1 | 익음 | 79 mm | 225 g |
| Pixabay 90990 | 3초 | 4 | 4 | 미숙 4 | 59 mm (57~61) | 109 g (101~121) |
| 팀원 촬영 | 13.6초 | 35 | 14 | 미숙 34, 보류 1 | 74 mm (53~81) | 196 g (85~240) |

## 한계

- **익음도:** 팀원 영상의 사과는 노란 바탕에 붉은 줄이 지는데도 거의 다 "미숙"으로 나왔습니다. 익음도 모델은 다 익으면 전체가 빨개지는 후지 사진으로 학습했습니다. 이 품종을 판정하려면 같은 품종의 라벨 자료가 필요합니다.
- **지름·무게:** 영상에는 깊이가 없어 색·모양만으로 후지 기준 지름을 추정했습니다. 그래서 멀리 있는 작은 사과가 가까운 큰 사과보다 크게 나올 수 있습니다. 무게는 그 지름으로 계산한 값입니다. 영상 아래에 이 사실을 표시했습니다.
- **팀원 영상:** 정답이 없어 정확도를 재지 못했습니다. 몇 프레임에 정답을 만들면 검출·윤곽 모두 평가하고 학습에도 쓸 수 있습니다.

## 파일과 실행 위치

스크립트는 자기 폴더 옆에 결과를 쓰고(`cache/`, 영상), `..\검출재학습`의 프레임·예측을 읽습니다. 그래서 `D:\Apple-harvest-data\13주차_실험\과수원_후처리`에서 실행합니다. 이 폴더는 그 스크립트와 숫자 결과를 기록으로 옮긴 것입니다.

- 영상, 프레임 그림, 캐시는 Git 밖에 둡니다(Pixabay 라이선스, 용량). 위치는 `D:\Apple-harvest-data\13주차_실험\과수원_후처리`, `D:\Apple-harvest-data\13주차_실험\검출재학습`입니다.
- 최종 영상은 `사과옆_익음도_지름_무게_영상.mp4`입니다.
- 다른 세션이 먼저 쓴 것: `orchard_demo.py`, `render_demo.py`, `refine_foreground.py`, `confirm_apples.py`, `check_photo_edges.py`, `rgb_size_reference.py`, `size_video.py`, `check_rgb_size.py`, `inline_labels.py`, `close_contours.py`, `결과_후처리_처음.md`
- 이 세션이 더한 것: `detect_more.py`, `inline_labels_v2.py`, `sam_outlines.py`, `friend_clip.py`, `video_results.py`, `fp_audit.py`, `결과_라벨개선_중간.md`

```powershell
$yolo = 'C:\apple-harvest-vision\.venv-yolo\Scripts\python.exe'
$py = 'C:\Users\sclov\PycharmProjects\Graduation-project\.venv\Scripts\python.exe'
Set-Location 'D:\Apple-harvest-data\13주차_실험\과수원_후처리'
& $yolo -X utf8 -B friend_clip.py                     # 팀원 영상: 프레임, v4 small·nano 예측, COCO 참고 검출
& $py -X utf8 -B detect_more.py                       # 합치기와 채점 (시험 4구간)
& $py -X utf8 -B detect_more.py --export-selected     # 표시할 사과 (시험 4구간)
& $py -X utf8 -B video_results.py --select            # 표시할 사과 (팀원 영상)
& $yolo -X utf8 -B sam_outlines.py 91515_t1 126036_t1 47166_t1 90990_t1 friend_t1 --batch
& $py -X utf8 -B video_results.py --values            # 0.5초 규칙, 값, 채점, 요약
& $py -X utf8 -B inline_labels_v2.py --videos         # 라벨 영상
& $py -X utf8 -B inline_labels_v2.py --videos --no-size   # 익음도만 표시한 라벨 영상 (12/1 추가, 최종 시연용)
& $py -X utf8 -B fp_audit.py                          # 오검출 특징, 팀원 영상 사과별 타일
```
