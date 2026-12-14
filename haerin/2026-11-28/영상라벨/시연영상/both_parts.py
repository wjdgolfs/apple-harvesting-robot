"""Shared pieces for the --approach both demo videos (12/14): numbers per cup mode, the pink example frame."""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, r"D:\Apple-harvest-data\통합데모_개선본\흡착점")
from suction_force import Assumptions, required  # noqa: E402

D = r"D:\Apple-harvest-data\13주차_실험"
CALYX, SIDE = "악와부 후보", "옆면 후보"


def numbered_set(decisions_path):
    out = set()
    for line in open(decisions_path, encoding="utf-8"):
        d = json.loads(line)
        if d.get("order") is not None:
            out.add((d["scene"], d["id"]))
    return out


def numbers(csv_path, sum_path, decisions_path=None):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    ripe = [r for r in rows if r["ripeness"] == "익음"]
    summary = json.load(open(sum_path, encoding="utf-8"))
    a_cal = Assumptions(cup_mm=40.0, supply_kpa=65.0, friction=0.5, detach="support_twist_pull")
    a_side = Assumptions(cup_mm=40.0, supply_kpa=65.0, friction=0.5, detach="side_twist_pull")
    holds, cal, side, f_cal, f_side = {}, 0, 0, [], []
    numbered = numbered_set(decisions_path) if decisions_path else None
    for r in ripe:
        c, s = int(r.get(f"frames_{CALYX}", 0)), int(r.get(f"frames_{SIDE}", 0))
        if numbered is not None and (r["source"], int(r["id"])) not in numbered and c + s > 0:
            holds["(화면 가장자리)"] = holds.get("(화면 가장자리)", 0) + 1  # cup spot only at the frame edge, never ordered
            continue
        if c + s == 0:
            st = max((k for k in r if k.startswith("frames_보류")), key=lambda k: int(r[k]))
            holds[st] = holds.get(st, 0) + 1
            continue
        w = float(r["weight_g"])
        if c >= s:
            cal += 1
            f_cal.append(required(w, a_cal)["required_force_n"])
        else:
            side += 1
            f_side.append(required(w, a_side)["required_force_n"])
    hold_txt = ", ".join(f"{k[k.index('(') + 1:-1]} {v}개" for k, v in sorted(holds.items(), key=lambda kv: -kv[1]))
    rng = lambda xs: ("-" if not xs else f"{min(xs):.0f} N" if round(min(xs)) == round(max(xs)) else f"{min(xs):.0f}~{max(xs):.0f} N")
    return dict(ripe=len(ripe), numbered=sum(summary["numbered_apples"].values()), cal=cal, side=side,
                holds=sum(holds.values()), hold_txt=hold_txt, f_cal=rng(f_cal), f_side=rng(f_side),
                scenes=len(summary["numbered_apples"]))


def pink_example(decisions_path, order, fps_of, prefer=("31182856_d2", "91515_d1", "5485677_d1")):
    """Ripe apple with the longest run of calyx-cup frames in the 3 s scene video -> (video frame, landmark xy)."""
    best = {}
    for line in open(decisions_path, encoding="utf-8"):
        d = json.loads(line)
        if d["ripeness"] == "익음" and d["state"] == CALYX and d.get("xy"):
            x, y = d["xy"]
            if 130 < x < 1150 and 130 < y < 590:  # whole cup circle well inside the frame
                best.setdefault((d["scene"], d["id"]), []).append((d["frame"], d["xy"]))
    if not best:
        return None
    rank = lambda kv: (-(prefer.index(kv[0][0]) if kv[0][0] in prefer else len(prefer)), len(kv[1]))
    (scene, _), runs = max(best.items(), key=rank)
    k, xy = runs[len(runs) // 2]
    j = order.index(scene) * 90 + int(round(k * 30 / fps_of(scene)))
    return j, xy, scene


def crop_around(xy, w=700, W=1280, H=720):
    h = w * H / W
    x0 = min(max(xy[0] - w / 2, 0), W - w)
    y0 = min(max(xy[1] - h / 2 - 60, 0), H - h)  # a little higher so the label above the apple clears the title
    return (x0, y0, x0 + w, y0 + h)
