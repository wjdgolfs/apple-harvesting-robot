"""Calibrate on the FRESH validation split, export a standalone model and score unseen crops."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from calyx_model import ContactNet, image_tensor, read_peaks
from calyx_data import review_crops

HERE = Path(__file__).resolve().parent
TOLERANCE = .1  # fraction of a crop side (= 12.5% of the longer fruit-box side)


def counts(rows, peaks, threshold):
    visible = np.array([r["visible"] == "yes" for r in rows])
    hidden = np.array([r["visible"] == "no" for r in rows])
    issue = peaks[:, 2] >= threshold
    refs = np.array([r["xy_crop"] or [np.nan, np.nan] for r in rows])
    distance = np.linalg.norm(peaks[:, :2] - refs, axis=1)
    correct = visible & issue & (distance <= TOLERANCE)
    return dict(observations=len(rows), visible=int(visible.sum()), hidden=int(hidden.sum()),
                ambiguous=int((~visible & ~hidden).sum()), located=int(correct.sum()),
                misplaced=int((visible & issue & ~correct).sum()), missed=int((visible & ~issue).sum()),
                false_points=int((hidden & issue).sum()), ambiguous_issued=int((~visible & ~hidden & issue).sum()))


def select_threshold(rows, peaks):
    def objective(threshold):
        c = counts(rows, peaks, threshold)
        tp, fp = c["located"], c["false_points"] + c["misplaced"]
        fn = c["visible"] - tp
        return 2 * tp / max(1, 2 * tp + fp + fn), -fp, tp
    return float(max(np.unique(peaks[:, 2]), key=objective))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="data directory containing FRESH and orchard crops")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE/"calyx_locator.pt")
    p.add_argument("--coco", type=Path, help="local YOLOv8s-seg initialization used to construct the architecture")
    args = p.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ContactNet(args.coco or ck["coco"])
    model.load_state_dict(ck["state"])
    model.eval()
    model = torch.jit.freeze(torch.jit.trace(model, torch.zeros(1, 3, 128, 128)))
    report = dict(epoch=ck["epoch"], tolerance_crop=TOLERANCE, calibration="localized F1 on FRESH validation")
    sets = [("validation", "calyx_fresh_validation.jsonl"), ("fresh_test", "calyx_fresh_test.jsonl"),
            ("orchard_photos", "calyx_orchard_review.jsonl"), ("video_crops", "calyx_video_review.jsonl")]
    with torch.inference_mode():
        for name, filename in sets:
            rows, images = review_crops(args.root, HERE/filename)
            peaks = np.concatenate([read_peaks(model(image_tensor(images[i:i+32], "cpu")))
                                    for i in range(0, len(images), 32)])
            if name == "validation":
                threshold = select_threshold(rows, peaks)
                report["threshold"] = threshold
            report[name] = counts(rows, peaks, threshold)
    with args.out.open("wb") as stream:
        torch.jit.save(model, stream, _extra_files={"threshold.json": json.dumps(threshold)})
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
