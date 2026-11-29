"""Which ripeness errors are real? Splits every decision by what the labels say about the whole apple.

The labels are per photo ('mostly red'); the same apple gets 'ripe' in some photos and 'unripe' in others. So a
'ripe' call on an unripe-labelled photo is one of:
  * borderline : the same apple is labelled ripe in other photos (the visible side differs)
  * clear      : the apple is never labelled ripe in any photo
and an 'unripe' call on a ripe-labelled photo is clear when most photos of that apple are ripe.

Views whose apple touches the photo edge are reported separately (the robot holds them). Thresholds are the ones
select_model.py set on validation (ripe precision 80 %, 95 % of ripe kept out of 'unripe'), plus a stricter ripe
threshold set on validation so that no validation 'ripe' call lands on a never-ripe apple.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from usable_eval import geometry

HERE = Path(__file__).resolve().parent
MODELS = ("red_share", "color_logistic", "color_boosting", "finetune_seed1")


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as s:
        return list(csv.DictReader(s))


def summary(rows, s, hi, lo, share):
    y = np.array([r["label"] == "ripe" for r in rows])
    a = np.array([share[r["apple_id"]] for r in rows])
    ripe, unripe = s >= hi, s < lo
    out = dict(views=int(len(y)), ripe_views=int(y.sum()), ripe_calls=int(ripe.sum()), unripe_calls=int(unripe.sum()),
               hold=float(1 - (ripe | unripe).mean()),
               ripe_call_label_ripe=float(y[ripe].mean()) if ripe.any() else None,
               ripe_call_borderline=float((~y[ripe] & (a[ripe] > 0)).mean()) if ripe.any() else None,
               ripe_call_clear_error=float((a[ripe] == 0).mean()) if ripe.any() else None,
               ripe_views_found=float((ripe & y).sum() / max(1, y.sum())),
               unripe_call_clear_error=float((y[unripe] & (a[unripe] >= 0.5)).mean()) if unripe.any() else None,
               unripe_call_any_ripe_label=float(y[unripe].mean()) if unripe.any() else None)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["apple_id"]].append(i)
    ever = [k for k in by if share[k] > 0]
    never = [k for k in by if share[k] == 0]
    out["apples"] = dict(with_ripe_label=len(ever), never_ripe=len(never),
                         with_ripe_label_called_ripe_at_least_once=int(sum(ripe[by[k]].any() for k in ever)),
                         never_ripe_called_ripe_at_least_once=int(sum(ripe[by[k]].any() for k in never)))
    return out


def strict_threshold(rows, s, share, hi):
    """Lowest ripe threshold >= hi with no validation ripe call on a never-ripe apple."""
    never = np.array([share[r["apple_id"]] == 0 for r in rows])
    bad = s[never]
    return float(max(hi, bad.max() + 1e-9)) if len(bad) else hi


def main():
    sel = json.loads((HERE / "results/model_selection.json").read_text(encoding="utf-8"))
    val = read(HERE / "results/model_selection_val_scores.csv")
    test = [r for r in read(HERE / "results/model_selection_scores.csv") if r["cover_percent"] == "0"]
    report = dict(chosen=sel["chosen"], note=__doc__.strip(), splits={})
    for name, rows in (("validation", val), ("test", test)):
        share = defaultdict(list)
        for r in rows:
            share[r["apple_id"]].append(r["label"] == "ripe")
        share = {k: float(np.mean(v)) for k, v in share.items()}
        cut = np.array([geometry(r)[0] for r in rows])
        part = report["splits"][name] = {}
        for m in MODELS:
            if m not in rows[0]:
                continue
            s = np.array([float(r[m]) for r in rows])
            hi, lo = sel["thresholds"][m]
            if name == "validation":
                report.setdefault("strict_ripe_threshold", {})[m] = strict_threshold(rows, s, share, hi)
            strict = report.get("strict_ripe_threshold", {}).get(m, hi)  # no validation scores saved for the network
            keep = ~cut
            sub = [r for r, k in zip(rows, keep) if k]
            part[m] = dict(all_views=summary(rows, s, hi, lo, share), uncut_views=summary(sub, s[keep], hi, lo, share),
                           uncut_views_strict=summary(sub, s[keep], strict, lo, share))
    (HERE / "results/error_types.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, part in report["splits"].items():
        print("==", name)
        for m, e in part.items():
            for k in ("uncut_views", "uncut_views_strict"):
                x = e[k]
                print(f"{m:15s} {k:19s} calls {x['ripe_calls']:4d} labelRipe {x['ripe_call_label_ripe'] or 0:.2f} border {x['ripe_call_borderline'] or 0:.2f} "
                      f"clear {x['ripe_call_clear_error'] or 0:.3f} found {x['ripe_views_found']:.2f} hold {x['hold']:.2f} "
                      f"unripeClear {x['unripe_call_clear_error'] or 0:.3f} apples {x['apples']}")


if __name__ == "__main__":
    main()
