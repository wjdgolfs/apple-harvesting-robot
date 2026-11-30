#!/bin/bash
# Train one v4 model and run every evaluation on it (Git Bash). Usage: bash run_model.sh v4n|v4s
# Existing evaluation scripts are run unchanged; all their outputs go into this folder (--out), nothing committed is touched.
M="$1"
W="/c/apple-harvest-vision/haerin/2026-11-28"
Y="/c/apple-harvest-vision/.venv-yolo/Scripts/python.exe"
P="/c/Users/sclov/PycharmProjects/Graduation-project/.venv/Scripts/python.exe"
O="$W/검출재학습"
WT="../weights/close_$M.pt"
step() { echo "== $(date +%H:%M:%S) $*"; }
run() { "$@" > /dev/null 2>> "$O/logs/${M}_errors.log" || echo "FAIL: $*"; }
mkdir -p "$O/logs" "$O/정지사진_검증" "$O/지름"

cd "$O"
if [ ! -f "$W/weights/close_$M.pt" ]; then
  step "train $M"
  if [ -f "$O/runs/$M/weights/last.pt" ]; then run "$Y" -X utf8 -B train.py "$M" --resume; else run "$Y" -X utf8 -B train.py "$M"; fi
fi
[ -f "$W/weights/close_$M.pt" ] || { echo "FAIL: no weights for $M"; exit 1; }
step "video test predictions"
run "$Y" -X utf8 -B predict_video.py "$M"
cd "$W/검출추가학습" && step "validation splits" && run "$Y" -X utf8 -B val_both.py "$WT" --out "../검출재학습/정지사진_검증/검증분할_v4.json"
cd "$W/근접검증" && step "Multi-Stage close-range test" && run "$Y" -X utf8 -B evaluate_multistage.py "$WT" --out "../검출재학습/정지사진_검증/근접검증_$M"
cd "$W/통합" && step "24 validation photos, outlines" && run "$Y" -X utf8 -B best_input_size.py --weights "$WT" --sizes 640 --out "../검출재학습/정지사진_검증/우리사진24_$M.json"
cd "$W/지름" && step "diameter on the 24 held-out photos"
run "$Y" -X utf8 -B save_extra_masks.py --weights "$WT" --imgsz 640 --classes all --out "../검출재학습/지름/검출마스크_$M"
run "$P" -X utf8 -B heldout_diameter.py --masks "../검출재학습/지름/검출마스크_$M" --out "../검출재학습/지름/결과_$M"
step "demo photos with ripeness, diameter and weight labels"
run "$Y" -X utf8 -B save_extra_masks.py --weights "$WT" --photos demo --imgsz 640 --classes all --out "../검출재학습/지름/검출마스크_5장_$M"
cd "$W/통합데모_개선본" && run "$P" -X utf8 -B demo.py --device cpu --image _MG_2669_18.png _MG_2724_16.png _MG_2756_08.png _MG_2765_14.png _MG_2800_19.png --detections-dir "../검출재학습/지름/검출마스크_5장_$M/raw" --out "../검출재학습/데모_$M"
step "done $M"
