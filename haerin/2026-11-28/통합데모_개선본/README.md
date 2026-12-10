# 사과 수확 로봇 통합 데모 개선본

`--suction`은 꽃받침 쪽에서 받칠 후보점과 아래 접근 통로를 표시합니다. `--approach front`는 정면에서 30 mm 컵을 가정한 실험입니다. [아래 접근 계산과 검증](흡착점/README.md) · [영상 실험](흡착점/영상.md) · [Tevel 특허 도면](흡착점/특허도면/README.md)

`demo.py`는 RGB-D 사진과 사과별 윤곽을 받아 익음도·지름·예상 무게를 계산합니다. `compare_detections.py`는 같은 사진의 주석 윤곽과 검출 윤곽을 비교합니다. 두 스크립트 모두 `detection_input.py`로 사진명과 입력 형식을 확인합니다.

## 이 PC에서 실행

PowerShell에서 아래 명령을 실행합니다. 모델 가중치와 실험 설정은 기존 저장소 `C:\apple-harvest-vision`에서 읽고, 원본 RGB-D는 `D:\Apple-harvest-data`에서 읽습니다. 저장소를 옮긴 경우 `$env:APPLE_VISION_ROOT`에 새 저장소의 최상위 경로를 지정합니다. 데이터 경로는 `--data-root`로 변경할 수 있습니다.

```powershell
Set-Location 'D:\Apple-harvest-data\통합데모_개선본'
$py = 'C:\Users\sclov\PycharmProjects\Graduation-project\.venv\Scripts\python.exe'
$repo = if ($env:APPLE_VISION_ROOT) { $env:APPLE_VISION_ROOT } else { 'C:\apple-harvest-vision' }
$detections = Join-Path $repo 'haerin\2026-11-16\통합데모\detections_coco_x-seg'
& $py -B demo.py --device cpu --image _MG_2724_16.png --detections-dir $detections --out '.\결과화면'
```

`결과화면` 폴더에 사진별 결과 JSON과 입력·결과 이미지가 생성됩니다. 실행한 데모는 저장된 YOLOv8x-seg 검출 윤곽을 사용합니다. `--detections-dir`를 생략하면 데이터셋의 주석 윤곽을 사용합니다.

## 입력에서 확인하는 항목

- `<사진 파일명에서 확장자를 뺀 이름>.json` 안의 `image`가 분석할 파일명과 일치해야 합니다. 기존 팀 JSON 형식을 그대로 읽습니다.
- `instances`는 배열입니다. 빈 배열은 검출 0건으로 기록하며, 다음 사진 처리를 이어갑니다.
- 사과별 `id`는 사진 안에서 고유해야 합니다. `score`는 0~1, 생략 또는 `null`을 허용합니다.
- 사과마다 `polygon` 또는 `segmentation` 중 하나를 씁니다. `polygon`에는 원본 PNG 범위 안의 픽셀 좌표로 면적이 있는 윤곽 하나를 담습니다. 여러 조각이나 구멍이 있는 마스크는 `segmentation`에 압축하지 않은 COCO RLE(`size` = [높이, 너비], 열 방향, 첫 값은 배경 길이)로 담습니다. `detection_input.encode_rle`가 이 형식을 만듭니다.
- 입력 오류에는 파일명과 잘못된 항목을 표시합니다. 외부 검출 JSON으로 추론할 때는 비교용 정답표 읽기를 생략합니다.

## 검증 재실행

```powershell
& $py -B test_detection_input.py
$photos = '_MG_2669_18.png', '_MG_2724_16.png', '_MG_2756_08.png', '_MG_2765_14.png', '_MG_2800_19.png'
& $py -B compare_detections.py --device cpu --image $photos --detections-dir $detections --out '.\검증결과'
```

입력 회귀 테스트 9개가 통과했습니다(11월 28일). 두 조각과 구멍이 있는 마스크가 전달 후에도 픽셀 단위로 같은지, RLE의 열 방향·첫 배경 길이·길이 합계 검사를 포함합니다. 실제 RGB-D 두 장에 빈 검출과 검출 6건을 차례로 넣은 실행에서 두 사진의 결과 JSON에 각각 0개와 6개를 기록했습니다. 5장을 YOLO로 다시 추론해 RLE로 넘긴 결과는 저장된 윤곽 좌표의 결과와 같았습니다(`13주차_실험/통합/README.md`).

선택 사진 5장에서 주석 36개와 기존 COCO 검출 윤곽 31개를 다시 비교했습니다. IoU 0.5 기준으로 29개가 일치했고 주석 7개를 놓쳤으며 검출 2개는 짝지을 주석이 없었습니다. 이 데이터는 실측 사과에만 주석이 있습니다. 결과 JSON의 `precision`은 전체 검출 중 주석과 일치한 비율(29/31)입니다.

현재 기본 설정(미숙 문턱 0.54, 지름 참고 추정 포함)에서 검출 윤곽으로 바꾸면 일치한 29개 중 10개에서 익음도 판정이 바뀌었습니다. 보류에서 미숙으로 5개, 익음에서 보류로 3개, 익음에서 미숙으로 2개입니다. 29개 모두 양쪽에서 지름을 냈고 평균 절대 차이는 2.93 mm입니다. 캘리퍼 대비 오차는 주석 윤곽 3.64 mm, 검출 윤곽 4.24 mm입니다. 이 결과와 RGB 보정 윤곽의 비교는 `D:\Apple-harvest-data\13주차_실험\통합`에 있습니다. 검출기는 COCO 모델이며, 팀 가중치(best.pt)로 다시 검출하는 단계가 남았습니다.

`검증결과` 폴더는 11월 23일 설정으로 만든 이전 결과입니다(판정 변화 10개: 익음 → 보류 5개, 보류 → 미숙 5개, 양쪽 지름 18개의 평균 차이 2.77 mm). 수치와 사과별 내역은 [이전 비교 결과](검증결과/detection_comparison.json)에, 원본 위치와 판정 예시는 [윤곽별 익음도 사례](검증결과/익음도_사례_정답윤곽_대_검출윤곽.png)에 있습니다. 원본 이미지와 깊이 자료는 Gené-Mola 외의 AmodalAppleSize_RGB-D(CC BY 4.0)입니다. 검증 이미지는 원본을 자르고 주석·예측을 덧그렸습니다. [데이터 출처](https://doi.org/10.34810/data916)
