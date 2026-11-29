"""Reproduce fruit-level soft supervision and a five-view experiment with fixed apple identities."""

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def group_rows(rows, key):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row[key]].append(i)
    return groups


def ripe_labels(rows):
    return np.array([r["label"] == "ripe" for r in rows])


def fruit_shares(rows):
    labels = ripe_labels(rows)
    return {apple: float(labels[ix].mean()) for apple, ix in group_rows(rows, "apple_id").items()}


def frame(row):
    return row["filename"].rsplit("_", 1)[0]


def geometries(data):
    meta = {}
    for split in ("train", "val", "test"):
        obj = json.loads((data / split / f"{split}_via_final.json").read_bytes())
        for tile in obj.get("_via_img_metadata", obj).values():
            meta[tile["filename"]] = split, tile["regions"]
    return meta


def outline(meta, row):
    split, regions = meta[row["filename"]]
    shape = regions[int(row["region_index"])]["shape_attributes"]
    return split, list(zip(shape["all_points_x"], shape["all_points_y"]))


def shape_stats(meta, row):
    _, points = outline(meta, row)
    xs, ys = np.array(points).T
    cut = min(xs.min(), ys.min()) <= 147 or max(xs.max(), ys.max()) >= 1150
    area = abs(float(xs @ np.roll(ys, 1) - ys @ np.roll(xs, 1))) / 2
    return cut, area


def summarize(y, scores, shares, hi, lo):
    ripe = scores >= hi
    unripe = scores < lo
    hold = ~(ripe | unripe)
    return {
        "n": len(y), "ripe_labels": int(y.sum()),
        "ripe_calls": int(ripe.sum()), "unripe_calls": int(unripe.sum()),
        "holds": int(hold.sum()), "hold_rate": float(hold.mean()),
        "never_ripe_among_ripe_n": int((ripe & (shares == 0)).sum()),
        "never_ripe_among_ripe_rate": float((shares[ripe] == 0).mean()) if ripe.any() else None,
        "photo_ripe_among_unripe_n": int((unripe & y).sum()),
        "photo_ripe_among_unripe_rate": float(y[unripe].mean()) if unripe.any() else None,
        "ripe_photo_precision": float(y[ripe].mean()) if ripe.any() else None,
        "ripe_photo_recall": float((ripe & y).sum() / y.sum()) if y.any() else None,
        "photo_ap": float(average_precision_score(y, scores)) if y.any() else None,
        "label_share_mae": float(np.abs(scores - shares).mean()),
    }


def calibrate(y, clean_shares, scores, ref):
    # The two models emit different score scales. Match the existing false-call budgets on uncut validation.
    cand = np.unique(np.r_[scores, np.nextafter(scores.max(), np.inf)])
    hi = cand[-1]
    for t in cand:
        calls = scores >= t
        if calls.any() and y[calls].mean() >= 0.8 and not (clean_shares[calls] == 0).any():
            hi = t
            break
    feasible = [t for t in cand if t <= hi and (y & (scores < t)).sum() <= ref["photo_ripe_among_unripe_n"]]
    return float(hi), float(max(feasible))


def multiview(rows, cut, area, scores, hi, lo):
    groups = group_rows(rows, "apple_id")
    shares = fruit_shares(rows)
    cohort, selected, reference = [], [], []
    for apple, idx in sorted(groups.items()):
        by_frame = {}
        for i in idx:
            if cut[i]:
                continue
            f = frame(rows[i])
            if f not in by_frame or area[i] > area[by_frame[f]]:
                by_frame[f] = i
        if len(by_frame) < 5:
            continue
        first_five = [by_frame[k] for k in sorted(by_frame)[:5]]
        cohort.append(apple)
        selected.append(first_five)
        reference.append(shares[apple])
    selected = np.array(selected)
    shares_array = np.array(reference)
    methods = {
        "first": scores[selected[:, 0]],
        "largest_visible": scores[selected[np.arange(len(cohort)), area[selected].argmax(axis=1)]],
        "mean_five": scores[selected].mean(axis=1),
    }
    out = {}
    for name, s in methods.items():
        r = s >= hi
        u = s < lo
        y = shares_array >= 0.5
        out[name] = {"apples": len(s), "majority_ripe": int(y.sum()), "holds": int((~(r | u)).sum()),
                     "ripe_calls": int(r.sum()), "never_ripe_among_ripe_n": int((r & (shares_array == 0)).sum()),
                     "majority_ripe_called_unripe": int((u & y).sum()),
                     "majority_wrong_among_decided": int(((r & ~y) | (u & y)).sum())}
    return out


def pictured_cases(out, data, meta, rows, cut, area, features):
    label = ripe_labels(rows)
    groups = group_rows(rows, "apple_id")
    available = {}
    for apple, indices in groups.items():
        full = [i for i in indices if not cut[i]]
        if len(indices) >= 6 and {bool(label[i]) for i in full} == {False, True}:
            available[apple] = full
    selected = []
    for target in (.2, .5, .8):
        if not available:
            break
        apple = min(available, key=lambda a: (abs(label[groups[a]].mean() - target), a))
        full = available.pop(apple)
        # Prefer contradictory labels from the same raw exposure, then pick the largest shared visible area.
        pairs = [(i, j) for i in full if label[i] for j in full if not label[j]]
        i, j = max(pairs, key=lambda ij: (frame(rows[ij[0]]) == frame(rows[ij[1]]),
                                          min(area[ij[0]], area[ij[1]]), -ij[0], -ij[1]))
        selected.append((apple, i, j))
    canvas = Image.new("RGB", (1120, 122 + len(selected) * 202 + 56), "#f8f7f1")
    draw = ImageDraw.Draw(canvas)
    font = lambda sz: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", sz)
    draw.text((32, 15), "같은 사과에 익음과 미숙 라벨이 함께 붙은 사례", font=font(30), fill="#17392d")
    draw.text((32, 70), "잘리지 않은 실제 과실 영역입니다. 선은 주석 윤곽이며, 두 사진은 같은 과실 ID입니다.",
              font=font(19), fill="#445b51")
    details = []
    for r, (apple, i, j) in enumerate(selected):
        y = 122 + 202 * r
        ids = groups[apple]
        count = int(label[ids].sum())
        info = {"apple": apple, "ripe_views": count, "total_views": len(ids),
                "same_raw_frame": frame(rows[i]) == frame(rows[j]), "examples": []}
        draw.line((32, y-8, 1085, y-8), fill="#bfccc1", width=1)
        draw.text((32, y+30), "과실 " + apple, font=font(23), fill="#17392d")
        draw.text((32, y+70), f"익음 {count}/{len(ids)}영역", font=font(21), fill="#17392d")
        draw.text((32, y+107), "같은 원본 프레임" if info["same_raw_frame"] else "서로 다른 원본 프레임", font=font(15), fill="#506457")
        for col, k in enumerate((i, j)):
            x = 255 + 422 * col
            row = rows[k]
            split, points = outline(meta, row)
            with Image.open(data / split / "images" / row["filename"]) as src:
                photo = src.convert("RGB")
            xs, ys = zip(*points)
            size = round(max(max(xs)-min(xs)+1,max(ys)-min(ys)+1)*1.25)
            x1 = round((min(xs)+max(xs)-size)/2)
            y1 = round((min(ys)+max(ys)-size)/2)
            cropped = photo.crop((x1,y1,x1+size,y1+size)).resize((172,172),Image.Resampling.LANCZOS)
            scaled = [((xx-x1)*172/size,(yy-y1)*172/size) for xx, yy in points]
            ImageDraw.Draw(cropped).line(scaled+scaled[:1],fill="#75e0c3",width=1)
            canvas.paste(cropped,(x,y))
            red = float(features[row["row"]][0])
            draw.text((x+183,y+22), "사진 라벨  "+("익음" if label[k] else "미숙"),font=font(19),fill="#17392d")
            draw.text((x+183,y+63), f"붉은 픽셀 {red:.0%}",font=font(18),fill="#34493d")
            draw.text((x+183,y+103), row["filename"].replace(".png",""),font=font(15),fill="#53675b")
            info["examples"].append(dict(filename=row["filename"],region_index=row["region_index"],label=row["label"],red_pixel_fraction=red))
        details.append(info)
    draw.text((32,canvas.height-44), "사진 Gené-Mola 외, AmodalAppleSize_RGB-D (CC BY 4.0) · 라벨 Zhu 외, Fuji-Ripeness-Size · 잘라내기·윤곽 표시",font=font(15),fill="#53675b")
    canvas.save(out / "익음도_혼합라벨_실제사례.png",optimize=True)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[2]/"2026-11-16"/"익음도보강")
    parser.add_argument("--data",type=Path,default=Path("D:/Apple-harvest-data/ripeness"))
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    by = defaultdict(list)
    for row in read_rows(opt.source/"cache/index.csv"):
        by[row["split"]].append(row)
    clean = {s:[r for r in rows if r["cover_percent"]=="0"] for s,rows in by.items()}
    for column in ("apple_id","filename"):
        sets = [{r[column] for r in clean[s]} for s in ("train","val","test")]
        if sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]:
            raise ValueError(f"Shared {column} across splits")
    with np.load(opt.source/"cache/color_features.npz") as z:
        features = dict(zip(z["keys"].tolist(),z["values"]))
    train = by["train"]
    shares = fruit_shares(clean["train"])
    counts = {a:len(ix) for a,ix in group_rows(train,"apple_id").items()}
    weights = np.array([1/counts[r["apple_id"]] for r in train])
    model = HistGradientBoostingRegressor(max_depth=3,learning_rate=.05,max_iter=200,random_state=20261116)
    model.fit(np.stack([features[r["row"]] for r in train]),[shares[r["apple_id"]] for r in train],
              sample_weight=weights / weights.mean())
    (opt.out/"weights").mkdir(exist_ok=True)
    with (opt.out/"weights"/"fruit_share_model.pkl").open("wb") as f:
        pickle.dump({"model":model,"input":"color_features.features/v1","target":"per-fruit fraction of ripe clean training views"},f)
    with (opt.source/"weights/ripeness_color_boosting.pkl").open("rb") as f:
        baseline=pickle.load(f)["model"]
    hi_base=json.loads((opt.source/"results/error_types.json").read_bytes())["strict_ripe_threshold"]["color_boosting"]
    lo_orig=json.loads((opt.source/"results/model_selection.json").read_bytes())["thresholds"]["color_boosting"][1]
    meta=geometries(opt.data)
    report={"target":"fraction of clean images labelled ripe for that fruit in its own split",
            "train_rows_with_augmentation":len(train),"unique_apples":{s:len(fruit_shares(v)) for s,v in clean.items()},
            "clean_regions":{s:len(v) for s,v in clean.items()},"thresholds":{},
            "scores":"fruit_share is a colour-based estimate of how often the fruit was labelled ripe, not physiological maturity",
            "policy":"Fit only on training, with equal total row weight per apple. Keep published baseline unless soft model reduces validation holds, preserves ripe-photo recall and both error budgets."}
    seen = {frame(r) for split in ("train","val") for r in clean[split]}
    limits={"baseline_original":(hi_base,lo_orig),"baseline_slide054":(hi_base,.54)}
    records=[]
    for split in ("val","test"):
        rows=clean[split]
        y=ripe_labels(rows)
        target=fruit_shares(rows)
        sfruit=np.array([target[r["apple_id"]] for r in rows])
        x=np.stack([features[r["row"]] for r in rows])
        base=baseline.predict_proba(x)[:,1]
        soft=np.clip(model.predict(x),0,1)
        g=[shape_stats(meta,r) for r in rows]
        cut=np.array([a for a,_ in g]); area=np.array([a for _,a in g])
        keep=~cut
        if split=="val":
            ref=summarize(y[keep],base[keep],sfruit[keep],hi_base,.54)
            limits["fruit_share"]=calibrate(y[keep],sfruit[keep],soft[keep],ref)
        masks={"uncut":keep,"all":np.ones(len(y),bool)}
        if split=="test":
            masks["unseen_frame_uncut"]=keep & np.array([frame(r) not in seen for r in rows])
        report[split]={}
        for name,(hi,lo) in limits.items():
            score=soft if name=="fruit_share" else base
            report[split][name]={scope:summarize(y[ix],score[ix],sfruit[ix],hi,lo) for scope,ix in masks.items() if ix.any()}
            report[split][name]["five_distinct_raw_frames"]=multiview(rows,cut,area,score,hi,lo)
        if split=="val":
            a=report[split]["fruit_share"]["uncut"]; b=report[split]["baseline_slide054"]["uncut"]
            report["selected_on_validation"]=("fruit_share" if a["holds"]<b["holds"] and
                a["never_ripe_among_ripe_n"]<=b["never_ripe_among_ripe_n"] and
                a["photo_ripe_among_unripe_n"]<=b["photo_ripe_among_unripe_n"] and
                a["ripe_photo_recall"]>=b["ripe_photo_recall"] else "baseline_slide054")
        if split=="test":
            report["examples"]=pictured_cases(opt.out,opt.data,meta,rows,cut,area,features)
        for i,r in enumerate(rows):
            records.append(dict(split=split,apple_id=r["apple_id"],filename=r["filename"],region_index=r["region_index"],
                            label=r["label"],edge_cut=int(cut[i]),visible_area_px=area[i],split_fruit_label_share=sfruit[i],
                            baseline_score=base[i],fruit_share_score=soft[i]))
    report["thresholds"]={key:{"ripe_ge":val[0],"unripe_lt":val[1]} for key,val in limits.items()}
    with (opt.out/"영역별_익음도.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    (opt.out/"익음도_검증결과.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(report["selected_on_validation"],report["thresholds"])
    print({s:{name:r["uncut"] for name,r in report[s].items()} for s in ("val","test")})


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
