# Multi-Stage Apple 근접 검증

12주차 발표의 다음 계획에서 윤종호 담당 항목은 "Multi-Stage Apple 근접 검증 (현재 모델·입력 640)"이었습니다. 이 자료는 사과를 가까이에서 찍어, 사과 하나가 화면 폭의 25% 이상을 차지하는 경우가 많습니다. 처음 평가 코드는 다른 세션이 `D:\Apple-harvest-data\13주차_실험\근접검증`에 썼고, 여기서 같은 방법으로 옮겨 네 모델을 평가했습니다.

## 자료

- A Multi-Stage, Pixel-Level Annotated Apple Dataset for Precision Agriculture Research (Mendeley Data, [doi 10.17632/gfcmdbvw65.4](https://doi.org/10.17632/gfcmdbvw65.4), CC BY 4.0)를 썼습니다. 후지·갈라 사과이고 사과마다 윤곽과 성숙 단계(미숙·반숙·익음) 라벨이 있습니다.
- 받은 `dataset-20260508.zip`(290 MB)은 Mendeley가 공개한 SHA-256 `049591af…de147ce`와 같았습니다. 위치는 `D:\Apple-harvest-data\multistage_apple_v4\`입니다(Git 밖).
- 평가는 시험 분할(`test_resize`, 640 × 480 사진 239장, 사과 409개)로만 했습니다.

## 학습·시험 분할의 겹침

제작자의 학습 분할에는 사진을 밝기나 잡음만 바꾼 복사본이 244장(`<사진>_brightness.jpg` 151장, `<사진>_noise.jpg` 93장) 있습니다. 일부 시험 사진은 그 원본이거나 거의 같은 사진입니다. 예를 들어 시험 `1290.jpg`가 학습 분할에는 `1290_brightness.jpg`로 있습니다.

그래서 '깨끗한 시험 사진'은 두 조건을 모두 만족하는 것만 셉니다. 학습·검증에 같은 원본 이름의 파일이 없어야 하고, 16 × 16 차분 해시가 학습·검증의 모든 사진과 30비트(256비트 중)보다 더 달라야 합니다. 무관한 사진끼리는 중앙값 127비트입니다. 이 조건을 만족하는 사진은 239장 중 183장, 사과 326개입니다. 학습에 Multi-Stage를 쓴 v3는 깨끗한 사진 결과로만 판단합니다.

## 결과

입력 640, 신뢰도 0.25, 원본 해상도 마스크로 IoU 0.5 이상을 일대일로 짝지었습니다(헝가리안 매칭). 거리 기록이 없어, 사람이 그린 상자의 폭을 화면 폭에 대한 비율로 묶어 가까움의 대용으로 씁니다.

| 깨끗한 시험 사진 183장 (사과 326개) | best.pt 원본 | v1 | v2 | **v3** |
|---|---:|---:|---:|---:|
| 찾은 사과 | 0 | 95 (29%) | 37 (11%) | **323 (99%)** |
| 화면 폭 25% 이상 (166개) | 0 | 34 | 6 | **165** |
| 화면 폭 10~25% (153개) | 0 | 55 | 29 | **151** |
| 미숙 / 반숙 / 익음 | 0 / 0 / 0 | 21 / 21 / 53 | 5 / 14 / 18 | **138 / 74 / 111** (140 / 74 / 111개 중) |
| 짝지어진 사과의 평균 IoU | – | 0.803 | 0.840 | **0.944** |
| 짝이 없는 검출 | 1,313 | 253 | 276 | 60 |

- 모델: best.pt는 팀 원본(MinneApple 8번째 epoch)입니다. v1은 AmodalAppleSize로만, v2는 MinneApple과 AmodalAppleSize로, v3는 Multi-Stage 학습 분할까지 세 자료를 함께 best.pt에서 이어 학습한 것입니다([검출추가학습](../검출추가학습/README.md)).
- 시험 239장 전체로 세면 0, 118, 49, 406개(409개 중)입니다. 다른 세션이 쓴 결과(원본 0개, v1 118개)와 같습니다.
- 원본 best.pt는 사과 하나 안에 작은 상자를 여러 개 그려 하나도 짝지어지지 않았습니다(아래 그림 첫 칸).
- v3가 비슷한 사진을 외운 것인지 보려고, 학습 사진과의 해시 거리별로 나눠 봤습니다. 90비트를 넘게 떨어진 157장에서도 292개 중 290개를 찾았습니다(v1은 88개). 다만 같은 자료 안(같은 과수원·카메라)의 결과이고, 다른 과수원이나 로봇 카메라에서는 확인하지 않았습니다.

![같은 근접 사진에서 best.pt, v1, v2, v3 윤곽](근접검증_윤곽예시.png)

그림의 사진은 깨끗한 시험 사진 중 큰 사과가 많은 예시로 골랐습니다. 이 사진에서 v1·v2는 하나도 찾지 못했지만, 전체 수치는 괄호 안의 값입니다.

## 재실행

```powershell
$yolo = 'C:\apple-harvest-vision\.venv-yolo\Scripts\python.exe'
Set-Location 'C:\apple-harvest-vision\haerin\2026-11-28\근접검증'
& $yolo -X utf8 -B evaluate_multistage.py ..\weights\minneapple_colab_epoch08_best.pt ..\weights\minneapple_epoch08_amodal_ft_v1.pt ..\weights\minneapple_epoch08_joint_ft_v2.pt ..\weights\minneapple_epoch08_joint_ft_v3.pt
& $yolo -X utf8 -B figure.py
```

결과는 `근접검증_결과.json`(전체와 깨끗한 사진, 크기·성숙 단계별)에 있습니다. 사과별 값과 학습 사진과의 해시 거리는 모델별 CSV에 있습니다.
