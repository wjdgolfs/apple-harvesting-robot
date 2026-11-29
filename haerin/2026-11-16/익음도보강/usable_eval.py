"""Ripeness under the conditions the robot actually decides in, with thresholds set for a usable precision.

Unit: one apple at one moment (raw frame). Tiles whose apple touches the photo edge are dropped (the robot holds
them, see 통합데모/demo.py); among the remaining tiles of the same apple and frame the one with the largest visible
outline is kept. Apple level: the mean score of k units of the same apple; reference = majority of its unit labels.

Thresholds come from validation units only: 'ripe' needs precision >= TARGET on validation; 'unripe' keeps 95 % of
validation ripe units out of the unripe call; in between is 'hold'. Candidates are compared on validation; the
test units are scored once at the end for the candidate chosen on validation (and, for reference, all others).
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision.models import resnet18

import locate
from train_compare import average_precision as ap, predict, three_way_thresholds

HERE = Path(__file__).resolve().parent
TARGET = 0.90
EDGE_LOW, EDGE_HIGH = 137 + 10, 1160 - 10
KS = (1, 3, 5)
DRAWS = 300
SIMPLE = {"red_share": 0, "color_logistic": 1, "color_boosting": 1, "color_logistic_uncut": 1, "finetune_seed1": 2, "stack": 3}


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as s:
        return list(csv.DictReader(s))


def geometry(r):
    _, box, pts = locate.region(r["filename"], r["region_index"])
    xs, ys = zip(*pts)
    area = 0.5 * abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs))))
    cut = min(xs) <= EDGE_LOW or min(ys) <= EDGE_LOW or max(xs) >= EDGE_HIGH or max(ys) >= EDGE_HIGH
    return cut, area


def units(rows):
    """Index of the kept row per (apple, frame) and the number of tiles dropped as cut."""
    best, cut_n = {}, 0
    for i, r in enumerate(rows):
        cut, area = geometry(r)
        if cut:
            cut_n += 1
            continue
        k = (r["apple_id"], re.match(r"(_MG_\d+)_", r["filename"])[1])
        if k not in best or area > best[k][1]:
            best[k] = (i, area)
    return np.array(sorted(i for i, _ in best.values())), cut_n


def decide(s, hi, lo):
    return np.where(s >= hi, "ripe", np.where(s < lo, "unripe", "hold"))


def outcome(y, d):
    called, said_no = d == "ripe", d == "unripe"
    decided = d != "hold"
    return dict(n=int(len(y)), ripe=int(y.sum()), hold_rate=float(1 - decided.mean()),
                ripe_call_precision=float(y[called].mean()) if called.any() else None,
                ripe_found=float((called & y).sum() / max(1, y.sum())),
                unripe_call_precision=float((~y[said_no]).mean()) if said_no.any() else None,
                decided_accuracy=float(((called & y) | (said_no & ~y)).sum() / max(1, decided.sum())),
                wrong_among_decided=int(((called & ~y) | (said_no & y)).sum()), decided=int(decided.sum()))


def apple_draws(ids, s, y, k, rng):
    """Mean score of k random units per apple (apples with >= k units); reference = majority label of all units."""
    by = defaultdict(list)
    for i, a in enumerate(ids):
        by[a].append(i)
    apples = [a for a, v in by.items() if len(v) >= k]
    truth = np.array([y[by[a]].mean() > 0.5 for a in apples])
    draws = np.array([[s[rng.choice(by[a], k, replace=False)].mean() for a in apples] for _ in range(DRAWS)])
    return apples, truth, draws


def main():
    idx = {r["row"]: r for r in read(HERE / "cache/index.csv")}
    rows = {sp: [r for r in idx.values() if r["split"] == sp and r["cover_percent"] == "0"] for sp in ("val", "test")}
    scores = {"val": {(r["filename"], r["region_index"]): r for r in read(HERE / "results/model_selection_val_scores.csv")},
              "test": {(r["filename"], r["region_index"]): r for r in read(HERE / "results/model_selection_scores.csv") if r["cover_percent"] == "0"}}
    z = np.load(HERE / "cache/color_features.npz")
    feat = dict(zip(z["keys"], z["values"]))

    # fine-tuned network on validation crops (test scores are already saved)
    ckpt = torch.load(HERE / "weights/ripeness_finetuned.pt", map_location="cpu", weights_only=True)
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 1)
    model.load_state_dict(ckpt["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    crops = np.load(HERE / "cache/crops.npy", mmap_mode="r")
    ft_val = predict(model.to(device), crops, [dict(r, row=int(r["row"])) for r in rows["val"]], device)
    check = predict(model, crops, [dict(r, row=int(r["row"])) for r in rows["test"][:50]], device)
    saved = np.array([float(scores["test"][r["filename"], r["region_index"]]["finetune_seed1"]) for r in rows["test"][:50]])
    if np.abs(check - saved).max() > 0.25 or np.corrcoef(check, saved)[0, 1] < 0.999:  # bfloat16 steps differ with batch size
        raise ValueError(f"Fine-tuned scores do not reproduce the saved test scores: {list(zip(check[:5], saved[:5]))}")

    # colour model trained on uncut train tiles only (clean + their synthetic-leaf copies)
    train = [r for r in idx.values() if r["split"] == "train"]
    keep = [r for r in train if not geometry(r)[0]]
    xtr = np.stack([feat[r["row"]] for r in keep]); ytr = np.array([r["label"] == "ripe" for r in keep])
    uncut_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)).fit(xtr, ytr)

    data = {}
    for sp in ("val", "test"):
        u, cut_n = units(rows[sp])
        rs = [rows[sp][i] for i in u]
        s = {n: np.array([float(scores[sp][r["filename"], r["region_index"]][n]) for r in rs])
             for n in ("red_share", "color_logistic", "color_boosting")}
        s["finetune_seed1"] = ft_val[u] if sp == "val" else np.array([float(scores[sp][r["filename"], r["region_index"]]["finetune_seed1"]) for r in rs])
        x = np.stack([feat[r["row"]] for r in rs])
        s["color_logistic_uncut"] = uncut_model.predict_proba(x)[:, 1]
        data[sp] = dict(rows=rs, y=np.array([r["label"] == "ripe" for r in rs]), ids=np.array([r["apple_id"] for r in rs]),
                        s=s, x=np.column_stack([x, s["finetune_seed1"]]), tiles=len(rows[sp]), cut=cut_n)

    # stack: colour features + network score, fitted on validation units; validation scores by apple-grouped CV
    v = data["val"]
    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    cv = np.zeros(len(v["y"]))
    for a, b in GroupKFold(5).split(v["x"], v["y"], v["ids"]):
        cv[b] = make().fit(v["x"][a], v["y"][a]).predict_proba(v["x"][b])[:, 1]
    v["s"]["stack"] = cv
    data["test"]["s"]["stack"] = make().fit(v["x"], v["y"]).predict_proba(data["test"]["x"])[:, 1]

    rng = np.random.default_rng(20261123)
    report = dict(target_precision=TARGET, units={sp: dict(tiles=d["tiles"], cut_tiles_dropped=d["cut"], units=int(len(d["y"])),
                                                         ripe_units=int(d["y"].sum()), apples=int(len(set(d["ids"]))))
                                                for sp, d in data.items()},
                  validation={}, test={})
    for n in SIMPLE:
        for sp in ("val", "test"):
            d = data[sp]; s = d["s"][n]
            e = dict(unit_ap=ap(d["y"], s))
            for k in KS:
                apples, truth, draws = apple_draws(d["ids"], s, d["y"], k, rng)
                if sp == "val":
                    th = three_way_thresholds(np.tile(truth, DRAWS), draws.ravel(), TARGET, 0.95)
                    report.setdefault("thresholds", {}).setdefault(n, {})[str(k)] = th
                hi, lo = report["thresholds"][n][str(k)]
                res = [outcome(truth, decide(row, hi, lo)) for row in draws]
                mean = {m: float(np.mean([r[m] for r in res if r[m] is not None])) if any(r[m] is not None for r in res) else None
                        for m in res[0]}
                e[f"k{k}"] = dict(apples=len(apples), ripe_apples=int(truth.sum()), ap=float(np.mean([ap(truth, row) for row in draws[:50]])),
                                  **{m: mean[m] for m in ("hold_rate", "ripe_call_precision", "ripe_found", "unripe_call_precision",
                                                          "decided_accuracy")})
            report["validation" if sp == "val" else "test"][n] = e
    val_ap = {n: report["validation"][n]["unit_ap"] for n in SIMPLE}
    best = max(val_ap.values())
    report["chosen"] = min((n for n in SIMPLE if val_ap[n] >= best - 0.02), key=lambda n: (SIMPLE[n], -val_ap[n]))
    # label ceiling: two uncut tiles of the same apple at the same moment, at least one ripe
    (HERE / "results/usable_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["units"], ensure_ascii=False), "chosen", report["chosen"])
    for part in ("validation", "test"):
        print("==", part)
        for n, e in report[part].items():
            print(f"{n:22s} unitAP {e['unit_ap']:.3f} | " + " | ".join(
                f"k{k}: AP {e[f'k{k}']['ap']:.2f} prec {e[f'k{k}']['ripe_call_precision'] or 0:.2f} found {e[f'k{k}']['ripe_found']:.2f} "
                f"hold {e[f'k{k}']['hold_rate']:.2f} acc {e[f'k{k}']['decided_accuracy']:.2f} (n{e[f'k{k}']['apples']},+{e[f'k{k}']['ripe_apples']})"
                for k in KS))


if __name__ == "__main__":
    main()
