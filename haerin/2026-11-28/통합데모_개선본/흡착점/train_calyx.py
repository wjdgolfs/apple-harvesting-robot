"""Train ContactNet to localize a visible calyx-side hollow within an apple crop.

Labels (FRESH, calyx_data.py crops):
- Positive weak labels use a Gaussian at the projected endpoint when facing >= 0.42.
- Negative weak labels use an empty heatmap when facing < 0.2.
- Intermediate angles are omitted. Image reviews replace weak labels, and ambiguous reviews are skipped.
Model selection uses the unambiguous FRESH validation reviews. export_calyx.py sets the operating threshold
on that split and scores the separate FRESH test, orchard photo and video observations.

  python train_calyx.py --root D:/Apple-harvest-data/FRESH --coco <yolov8s-seg.pt> --out calyx_training.pt
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from calyx_model import ContactNet, image_tensor, read_peaks

HERE = Path(__file__).resolve().parent
POS, NEG = 0.42, 0.2
GRID, SIGMA = 32, 1.0


def reviews(*names):
    out = {}
    for n in names:
        for line in (HERE / n).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def load_rows(root):
    with (root / "contact_crops.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def training_set(root):
    hand = reviews("calyx_fresh_review1.jsonl", "calyx_fresh_review2.jsonl")
    items = []
    for r in load_rows(root):
        if r["split"] != "train":
            continue
        if r["id"] in hand:
            h = hand[r["id"]]
            if h["visible"] != "uncertain":
                items.append((r["id"], h["xy_crop"] if h["visible"] == "yes" else None))
            continue
        facing = float(r["facing"])
        if facing >= POS:
            items.append((r["id"], [float(r["u"]), float(r["v"])]))
        elif facing < NEG:
            items.append((r["id"], None))
    return items


def read_crop(root, key):
    return cv2.imdecode(np.fromfile(str(root / "contact_crops" / f"{key}.jpg"), np.uint8), cv2.IMREAD_COLOR)


def augment(img, xy, rng):
    """Horizontal flip, scale/shift up to 10%, small rotation, brightness/contrast. The point moves with the image."""
    side = img.shape[0]
    scale = rng.uniform(.9, 1.1)
    angle = rng.uniform(-15, 15)
    shift = rng.uniform(-.08, .08, 2) * side
    m = cv2.getRotationMatrix2D((side / 2, side / 2), angle, scale)
    m[:, 2] += shift
    if rng.random() < .5:
        img = img[:, ::-1]
        xy = None if xy is None else [1 - xy[0], xy[1]]
    img = cv2.warpAffine(np.ascontiguousarray(img), m, (side, side), borderMode=cv2.BORDER_REPLICATE)
    if xy is not None:
        p = m @ np.array([xy[0] * side, xy[1] * side, 1.0])
        xy = [p[0] / side, p[1] / side]
        if not (0 <= xy[0] < 1 and 0 <= xy[1] < 1):
            xy = None
    a, b = rng.uniform(.75, 1.25), rng.uniform(-25, 25)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return img, xy


def heat_target(xys):
    yy, xx = np.mgrid[0:GRID, 0:GRID] + .5
    out = np.zeros((len(xys), GRID, GRID), np.float32)
    for i, xy in enumerate(xys):
        if xy is not None:
            out[i] = np.exp(-((xx - xy[0] * GRID) ** 2 + (yy - xy[1] * GRID) ** 2) / (2 * SIGMA ** 2))
            # A subpixel Gaussian otherwise rarely has any cell at the positive threshold.
            out[i].flat[np.argmax(out[i])] = 1.0
    return torch.from_numpy(out)


def focal_heat_loss(logits, target):
    """CenterNet focal loss on the heatmap (positives at the Gaussian peak, others down-weighted near it)."""
    p = logits.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1 - pos
    pos_loss = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = -(torch.log(1 - p) * p ** 2 * (1 - target) ** 4 * neg).sum()
    return (pos_loss + neg_loss) / max(1.0, pos.sum().item())


def score_hand(model, crops, labels, device):
    """labels: list of xy or None (hidden). Returns AUC (peak score: visible vs hidden) and localisation."""
    model.eval()
    with torch.no_grad():
        peaks = np.concatenate([read_peaks(model(image_tensor(crops[i:i + 64], device)))
                                for i in range(0, len(crops), 64)])
    vis = np.array([l is not None for l in labels])
    s = peaks[:, 2]
    pos, neg = s[vis], s[~vis]
    auc = float(((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean())) if len(pos) and len(neg) else None
    d = np.array([np.hypot(*(peaks[i, :2] - labels[i])) for i in np.nonzero(vis)[0]])
    return dict(auc=auc, n=len(labels), visible=int(vis.sum()),
                median_dist=float(np.median(d)) if len(d) else None,
                within_0_1=float((d < .1).mean()) if len(d) else None), peaks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "calyx_training.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    items = training_set(args.root)
    crops = {k: read_crop(args.root, k) for k, _ in items}
    val_hand = {k: v for k, v in reviews("calyx_fresh_validation.jsonl").items() if v["visible"] != "uncertain"}
    val_crops = [read_crop(args.root, k) for k in val_hand]
    val_labels = [r["xy_crop"] if r["visible"] == "yes" else None for r in val_hand.values()]
    n_pos = sum(xy is not None for _, xy in items)
    print(f"train {len(items)} crops ({n_pos} positive, {len(items) - n_pos} negative), hand val {len(val_crops)}",
          flush=True)

    model = ContactNet(args.coco).to(device)
    for p in model.encoder.parameters():  # ultralytics loads the COCO layers frozen; fine-tune them gently
        p.requires_grad = True
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([dict(params=model.encoder.parameters(), lr=2e-4), dict(params=head, lr=1e-3)],
                            weight_decay=1e-4)
    steps = args.epochs * ((len(items) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-4, 1e-3], total_steps=steps)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(items))
        t0, total = time.time(), 0.0
        for start in range(0, len(order), args.batch):
            batch = [augment(crops[items[i][0]], items[i][1], rng) for i in order[start:start + args.batch]]
            x = image_tensor([b[0] for b in batch], device)
            y = heat_target([b[1] for b in batch]).to(device)
            loss = focal_heat_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(batch)
        metrics, _ = score_hand(model, val_crops, val_labels, device)
        key = (metrics["auc"] or 0) + (metrics["within_0_1"] or 0)
        history.append(dict(epoch=epoch, loss=total / len(items), **metrics, seconds=round(time.time() - t0, 1)))
        print(json.dumps(history[-1]), flush=True)
        if best is None or key > best[0]:
            best = (key, epoch)
            torch.save(dict(state=model.state_dict(), coco=str(args.coco), epoch=epoch, grid=GRID,
                            labels=dict(positive_facing=POS, negative_facing=NEG, sigma=SIGMA)), args.out)
    (args.out.with_suffix(".json")).write_text(json.dumps(dict(best_epoch=best[1], history=history,
                                                               train=len(items), train_positive=n_pos), indent=1),
                                               encoding="utf-8")
    print("best epoch", best[1], "->", args.out)


if __name__ == "__main__":
    main()
