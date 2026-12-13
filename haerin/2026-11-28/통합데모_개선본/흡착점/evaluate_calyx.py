"""Score the calyx contact model on the hand-checked crops it never trained on (YOLO venv, 12/5).

Sets (calyx_*_review.jsonl): FRESH validation (72, used for model selection, so reported separately), orchard
photos from yolo_multistage_v1 (144) and apples in the four test videos + the team clip (39).
For apples whose hollow is visible, the predicted point is compared with the hand-marked centre and with two
fixed guesses: the bottom of the apple box (what a vertical stem axis gives, as the current bottom point does)
and the box centre. Distances are in crop units (crop side = 1.25 x the longer box side, so 0.1 = 12.5% of
the apple's width). The 'visible' threshold on the peak score is chosen on FRESH validation (best balanced
accuracy) and then applied unchanged to the other sets.
Writes calyx_evaluation.json and calyx_video_check.jpg (video apples: hand, model, bottom guess).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from calyx_data import apple_crop, crop_window
from calyx_model import ContactNet, image_tensor, read_peaks

HERE = Path(__file__).resolve().parent
DATA = Path("D:/Apple-harvest-data")


def load_set(name):
    return [json.loads(l) for l in (HERE / name).read_text(encoding="utf-8").splitlines()]


def crops_for(rows, kind):
    out = []
    for r in rows:
        if kind == "fresh":
            img = cv2.imdecode(np.fromfile(str(DATA / "FRESH/contact_crops" / f"{r['id']}.jpg"), np.uint8), 1)
            box = None
        elif kind == "orchard":
            frame = cv2.imdecode(np.fromfile(str(DATA / r["image"]), np.uint8), 1)
            box = r["box"]
            img = apple_crop(frame, box)
        else:
            clip, k, _ = r["id"].split("/")
            frame = cv2.imdecode(np.fromfile(str(DATA / "13주차_실험/검출재학습/frames" / clip / f"{int(k):04d}.png"), np.uint8), 1)
            box = r["box"]
            img = apple_crop(frame, box)
        out.append((img, box))
    return out


def bottom_guess(box):
    """Crop coordinates of the bottom-centre of the apple box (vertical stem axis)."""
    if box is None:
        return None
    x, y, s = crop_window(box)
    return [((box[0] + box[2]) / 2 - x) / s, (box[3] - y) / s]


def summarise(rows, peaks, thr, boxes):
    vis = np.array([r["visible"] == "yes" for r in rows])
    s = peaks[:, 2]
    pos, neg = s[vis], s[~vis]
    auc = float(((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean())) if len(pos) and len(neg) else None
    said = s >= thr
    out = dict(n=len(rows), visible=int(vis.sum()), auc=auc,
               said_visible=int(said.sum()), correct_visible=int((said & vis).sum()),
               precision=float((said & vis).sum() / max(1, said.sum())), recall=float((said & vis).sum() / max(1, vis.sum())))
    for name, pts in (("model", [peaks[i, :2] for i in range(len(rows))]),
                      ("box_bottom", [bottom_guess(b) for b in boxes]),
                      ("box_centre", [[.5, .5] for _ in rows])):
        d = [np.hypot(*(np.asarray(pts[i]) - rows[i]["xy_crop"])) for i in np.nonzero(vis)[0] if pts[i] is not None]
        if d:
            out[name] = dict(median=round(float(np.median(d)), 3), within_0_1=round(float(np.mean(np.array(d) < .1)), 3), n=len(d))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=HERE / "calyx_contact.pt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = ContactNet(ck["coco"])
    model.load_state_dict(ck["state"])
    model.to(device).eval()

    def predict(imgs):
        with torch.no_grad():
            return np.concatenate([read_peaks(model(image_tensor(imgs[i:i + 64], device))) for i in range(0, len(imgs), 64)])

    sets = dict(fresh_validation=("calyx_fresh_validation.jsonl", "fresh"),
                orchard=("calyx_orchard_review.jsonl", "orchard"), video=("calyx_video_review.jsonl", "video"))
    data = {}
    for key, (fname, kind) in sets.items():
        rows = load_set(fname)
        cb = crops_for(rows, kind)
        data[key] = (rows, [c for c, _ in cb], [b for _, b in cb], predict([c for c, _ in cb]))

    rows, _, _, peaks = data["fresh_validation"]
    vis = np.array([r["visible"] == "yes" for r in rows])
    cands = np.unique(peaks[:, 2])
    best = max(cands, key=lambda t: ((peaks[vis, 2] >= t).mean() + (peaks[~vis, 2] < t).mean()) / 2)
    thr = float(best)
    res = dict(weights=str(args.weights), epoch=ck.get("epoch"), threshold=thr,
               note="threshold chosen on fresh_validation (best balanced accuracy); distances in crop units")
    for key, (rows, _, boxes, peaks) in data.items():
        res[key] = summarise(rows, peaks, thr, boxes)
    (HERE / "calyx_evaluation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))

    rows, imgs, boxes, peaks = data["video"]
    tiles = []
    for r, img, box, p in zip(rows, imgs, boxes, peaks):
        t = cv2.resize(img, (192, 192), interpolation=cv2.INTER_CUBIC)

        def dot(xy, col, rad):
            cv2.circle(t, (int(xy[0] * 192), int(xy[1] * 192)), rad, col, 2, cv2.LINE_AA)
        if r["visible"] == "yes":
            dot(r["xy_crop"], (0, 0, 255), 9)          # hand: red
        b = bottom_guess(box)
        dot(b, (255, 200, 0), 5)                        # bottom guess: cyan
        if p[2] >= thr:
            dot(p[:2], (0, 255, 255), 5)                # model: yellow, only when it says visible
        cv2.rectangle(t, (0, 0), (192, 18), (0, 0, 0), -1)
        cv2.putText(t, f"{r['id'].split('/')[0][:8]} {r['visible']} s{p[2]:.2f}", (3, 13), 0, .4, (255, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    cv2.imencode(".jpg", sheet)[1].tofile(str(HERE / "calyx_video_check.jpg"))


if __name__ == "__main__":
    main()
