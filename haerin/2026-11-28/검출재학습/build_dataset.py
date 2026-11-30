"""Build the close-range YOLO-seg dataset from the labelled TRAIN/VAL segments and the joint data YAML (YOLO venv).

Every 3rd frame of each train/val segment becomes an image (consecutive frames are nearly identical). Each apple is
written as its largest outline polygon; "ignore" blobs and everything else stay background, so blurred bokeh, leaves
and roofs are negatives. TEST segments are never written here.
The joint YAML adds this set to the three datasets of v3 (검출추가학습/build_joint_yaml.py v2). The close-range train
folder is listed three times: about 180 frames next to 3,026 photos would otherwise barely count.
"""
import json
import shutil

import cv2
import numpy as np

import segments as seg

OUT = seg.DATA / "yolo_pixabay_close_v1"
STEP = 3
REPEAT = 3


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {"train": [0, 0], "val": [0, 0]}
    for name, (clip, role, start, length) in seg.SEGMENTS.items():
        if role == "test":
            continue
        meta = json.loads((seg.WORK / "segments" / f"{name}.json").read_text(encoding="utf-8"))
        w, h = meta["width"], meta["height"]
        rows = [json.loads(l) for l in (seg.WORK / "labels" / f"{name}.jsonl").open(encoding="utf-8")]
        for row in rows[::STEP]:
            k = row["frame"]
            stem = f"{name}_{k:04d}"
            (OUT / "images" / role).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / role).mkdir(parents=True, exist_ok=True)
            img = seg.imread(seg.WORK / "frames" / name / f"{k:04d}.png")
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (OUT / "images" / role / f"{stem}.jpg").write_bytes(buf.tobytes())
            lines = []
            for a in row["apples"]:
                c = max((np.array(c, float) for c in a["contours"]), key=lambda c: cv2.contourArea(c.astype(np.float32)))
                if len(c) < 3:
                    continue
                c = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), 1.0, True).reshape(-1, 2)
                if len(c) < 3:
                    continue
                xy = np.clip(c / [w, h], 0, 1).reshape(-1)
                lines.append("0 " + " ".join(f"{v:.5f}" for v in xy))
            (OUT / "labels" / role / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[role][0] += 1
            counts[role][1] += len(lines)
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: apple\n", encoding="utf-8")
    parts = ("minneapple_yolo_v1", "yolo_amodal_ft_v1", "yolo_multistage_v1")
    lines = [f"path: {seg.DATA.as_posix()}", "train:"] + [f"  - {p}/images/train" for p in parts]
    lines += [f"  - {OUT.name}/images/train"] * REPEAT
    lines += ["val:"] + [f"  - {p}/images/val" for p in parts] + [f"  - {OUT.name}/images/val"]
    lines += ["names:", "  0: apple", ""]
    joint = seg.DATA / "joint_minneapple_amodal_multistage_close_v4.yaml"
    joint.write_text("\n".join(lines), encoding="utf-8")
    summary = dict(step=STEP, repeat=REPEAT, train_images=counts["train"][0], train_apples=counts["train"][1],
                   val_images=counts["val"][0], val_apples=counts["val"][1], joint_yaml=joint.name)
    (seg.HERE / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
