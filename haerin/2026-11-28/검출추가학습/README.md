# 팀 모델 이어 학습: 작은 사과부터 가까운 사과까지

팀 모델(best.pt, MinneApple 8번째 epoch)은 MinneApple의 작은 사과만 배웠습니다. 크기 증강 없이 학습해, 사과가 크게 보이는 사진에서는 사과 하나 안에 작은 상자를 여러 개 그렸습니다. AmodalAppleSize 시연 5장은 36개 중 0개, Multi-Stage 근접 시험은 409개 중 0개를 찾았습니다. 그래서 best.pt에서 시작해 세 번 이어 학습했습니다. 입력은 팀 설정과 같은 640입니다.

| 모델 | 학습 자료 (사진 수) | 결과 |
|---|---|---|
| best.pt | MinneApple 518 | 팀 원본 |
| v1 `amodal_ft_v1` | AmodalAppleSize 1,467 | 우리 사진은 해결했지만 MinneApple을 잊음 |
| v2 `joint_ft_v2` | MinneApple 518 + AmodalAppleSize 1,467 | 둘 다 되지만 아주 가까운 사과는 못 찾음 |
| **v3 `joint_ft_v3`** | MinneApple 518 + AmodalAppleSize 1,467 + Multi-Stage 1,041 | **세 가지 모두 됨, 최종 후보** |

## 결과 요약

시험 사진은 학습과 모델 선택에 쓰지 않았습니다. AmodalAppleSize 평가 사진 29장의 사과와 원본 프레임은 학습에서 모두 뺐습니다. Multi-Stage는 학습 사진과 겹치지 않는 깨끗한 시험 사진만 셉니다([근접검증](../근접검증/README.md)).

| 평가 | best.pt | v1 | v2 | **v3** | COCO x-seg (1280) |
|---|---:|---:|---:|---:|---:|
| MinneApple 검증 152장, 박스 / 마스크 mAP50 | 73.0 / 62.4% | 1.8 / 4.1% | 68.9 / 63.2% | **69.4 / 62.9%** | – |
| AmodalAppleSize 검증 239장, 박스 / 마스크 mAP50 | 0.0 / 0.0% | 88.5 / 87.2% | 87.3 / 86.6% | **86.5 / 85.2%** | – |
| Multi-Stage 근접 시험, 찾은 사과 (깨끗한 326개) | 0 | 95 | 37 | **323** | – |
| 우리 시험 24장, 찾은 사과 (117개) | 2 | 102 | 103 | **98** | 77 |
| 24장 평균 IoU · 경계 F1 | – | 0.873 · 0.666 | 0.873 · 0.643 | **0.861 · 0.618** | 0.821 · 0.286 |
| 24장 지름 오차: 같은 사과의 주석 윤곽 → 검출 윤곽 | – | 5.34 → 4.97 mm | 5.28 → 5.16 mm | **4.69 → 4.82 mm** | 5.05 → 5.64 mm |
| 24장 익음도 판정이 주석 윤곽과 다른 수 | – | 1 / 102 | 2 / 103 | **2 / 97** | 6 / 77 |
| 시연 5장, 찾은 사과 (36개) | 0 | 31 | 32 | **32** | 29 |

- 검증 mAP는 Ultralytics 검증(입력 640, 신뢰도 0.001, IoU 0.7)이고, 모든 모델을 같은 설정으로 다시 쟀습니다(`val_both.py`). 원본 best.pt의 MinneApple 값은 팀 기록(박스 73.03%, 마스크 61.02%)과 거의 같게 재현됐습니다.
- v3는 MinneApple 박스 mAP50이 원본보다 3.6%p 낮고, 마스크 mAP50·mAP50-95(23.1% 대 20.2%)는 같거나 높습니다.
- v3의 24장 지름은 같은 사과를 사람 윤곽으로 잰 값과 차이가 없습니다. 차이는 +0.13 mm이고 95% 범위는 −0.49~+0.75 mm, 편향은 −0.36 mm입니다. 지름 모델은 이 사과들을 빼고 다시 맞췄습니다([지름 재확인](../지름/README.md)).
- 미숙 라벨 사과를 익음으로 판정한 경우는 24장에서 모든 모델이 0이었습니다(v3 기준 라벨 94개). 시연 5장에서는 v1·v2·v3 모두 같은 사과 하나(`_MG_2669_18`의 0206)로, 사람 윤곽으로도 '보류'가 나오는 경계 사례입니다.
- RGB 보정은 세 모델 모두에서 경계 F1과 지름을 나쁘게 해 쓰지 않습니다.

## 학습 자료

| 자료 | 학습 | 검증 | 만든 방법 |
|---|---|---|---|
| MinneApple | 518장 · 22,082개 | 152장 · 6,101개 | 공식 `detection.tar.gz`(1.7 GB, CC BY-NC-SA 3.0 US)를 받아 팀 스크립트 `convert_masks_to_yolo.py`, `prepare_dataset_config.py`로 팀 분할을 다시 만듦. 마스크·이미지 670쌍의 SHA-256이 `splits/minneapple_v1/manifest.csv`와 모두 같음 |
| AmodalAppleSize | 1,467장 · 4,928개 | 239장 · 813개 | `build_dataset.py`. 평가 사진 29장의 사과 115개나 같은 원본 프레임이 있는 사진 1,412장을 뺌 |
| Multi-Stage Apple | 1,041장 · 1,981개 | 126장 · 185개 | `build_multistage.py`. 640 × 480, 성숙 단계 이름은 버리고 한 클래스. 시험 분할은 쓰지 않음 |

데이터셋과 원자료는 `D:\Apple-harvest-data`의 `minneapple_official`, `minneapple_yolo_v1`, `yolo_amodal_ft_v1`, `multistage_apple_v4`, `yolo_multistage_v1`에 있습니다(Git 밖). 여러 자료를 묶는 설정은 `build_joint_yaml.py`가 만듭니다.

## 학습 설정과 경과

- 세 모델 모두 best.pt에서 시작했습니다. 입력 640, AdamW, lr0 0.001, seed 42, 배치 16이고, 증강은 Ultralytics 기본값(모자이크, 크기 ±50%, 이동, 좌우 뒤집기, 색 변화)입니다. 최대 40 epoch이고, 검증이 10 epoch 동안 나아지지 않으면 멈춥니다.
- epoch는 각 모델의 검증 분할로 골랐습니다. 여러 자료를 함께 쓸 때는 검증 분할을 합쳐서 골랐고, 사과 수가 가장 많은 MinneApple 검증의 비중이 큽니다.

| 모델 | 고른 epoch / 멈춘 epoch | 학습 시간 | 가중치 (7.0 MB, SHA-256 앞부분) |
|---|---|---|---|
| v1 | 25 / 35 | 약 22분 | `minneapple_epoch08_amodal_ft_v1.pt` (`9b9306b9`) |
| v2 | 18 / 28 | 41분 | `minneapple_epoch08_joint_ft_v2.pt` (`cf2c2f8c`) |
| v3 | 15 / 25 | 44분 | `minneapple_epoch08_joint_ft_v3.pt` (`98c115d4`) |

- v1은 31번째 epoch에서 데이터 읽기 작업자가 PC 메모리를 받지 못해 한 번 멈췄고, `last.pt`에서 작업자 2개로 이어 학습했습니다. v2·v3는 처음부터 작업자 2개로 돌렸습니다.
- 가중치는 `..\weights\`에 있고 Git에는 올리지 않습니다. 학습 기록은 `*_results.csv`, 설정은 `*_args.yaml`에 있습니다.

## 한계

- 세 자료 모두 정지 사진이고, 시험 사진은 학습 자료와 같은 과수원·카메라에서 나왔습니다. 사과와 사진은 겹치지 않지만, 다른 과수원이나 로봇 카메라 영상에서 같은 성능이 나오는지는 확인하지 않았습니다.
- Multi-Stage는 학습·시험 분할에 증강 복사본이 섞여 있어 깨끗한 사진만 셌습니다. 검증 분할에도 같은 문제가 있어, v3의 Multi-Stage 검증 mAP(98.9%)는 판단에 쓰지 않습니다.
- MinneApple은 비상업(CC BY-NC-SA 3.0 US) 라이선스입니다. 이 자료로 학습한 가중치는 수업·연구 목적으로만 씁니다.
- 뒷줄 나무의 사과는 AmodalAppleSize에 주석이 없어 배경으로 학습됐습니다.

## 재실행

```powershell
$yolo = 'C:\apple-harvest-vision\.venv-yolo\Scripts\python.exe'
Set-Location 'C:\apple-harvest-vision\haerin\2026-11-28\검출추가학습'
& $yolo -X utf8 -B build_dataset.py
& $yolo -X utf8 -B build_multistage.py
& $yolo -X utf8 -B build_joint_yaml.py --version v2
& $yolo -X utf8 -B train.py --data 'D:\Apple-harvest-data\joint_minneapple_amodal_multistage_v2.yaml' --name joint_ft_v3 --workers 2
& $yolo -X utf8 -B val_both.py ..\weights\minneapple_epoch08_joint_ft_v3.pt
```

MinneApple 팀 분할은 저장소 최상위에서 다시 만듭니다. 원본 `detection.tar.gz`는 `D:\Apple-harvest-data\minneapple_official`에 풀어 둡니다.

```powershell
Set-Location 'C:\apple-harvest-vision'
& $yolo -X utf8 -B convert_masks_to_yolo.py --root 'D:\Apple-harvest-data\minneapple_official\detection\train' --output 'D:\Apple-harvest-data\minneapple_yolo_v1'
& $yolo -X utf8 -B prepare_dataset_config.py --source 'D:\Apple-harvest-data\minneapple_official\detection\train' --dataset 'D:\Apple-harvest-data\minneapple_yolo_v1' --yaml 'D:\Apple-harvest-data\minneapple_yolo_v1\data.yaml'
```

v1은 `train.py`(기본값), v2는 `build_joint_yaml.py --version v1` 다음 `train.py --data ...joint_minneapple_amodal_v1.yaml --name joint_ft_v2`로 만듭니다. 시험 사진 평가는 [통합 평가](../통합/README.md#재실행), [지름 재확인](../지름/README.md#재실행), [근접검증](../근접검증/README.md#재실행)에 있고, 경계 F1 비교는 `윤곽_경계비교.json`에 있습니다.

원본 이미지와 주석: Gené-Mola 외 AmodalAppleSize_RGB-D (CC BY 4.0, [doi 10.34810/data916](https://doi.org/10.34810/data916)), Häni 외 MinneApple (CC BY-NC-SA 3.0 US, [doi 10.13020/8ecp-3r13](https://doi.org/10.13020/8ecp-3r13)), Multi-Stage Apple (CC BY 4.0, [doi 10.17632/gfcmdbvw65.4](https://doi.org/10.17632/gfcmdbvw65.4)).
