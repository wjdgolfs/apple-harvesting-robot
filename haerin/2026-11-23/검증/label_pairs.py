"""Same apple, same raw frame, overlapping tiles: how often do labels differ, and is it about the apple being cut?"""
import csv, itertools, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "익음도보강")
import locate  # noqa: E402

LOW, HIGH = 137 + 10, 1160 - 10
rows = list(csv.DictReader(open("integration/results/linked_instances.csv", encoding="utf-8-sig")))
for r in rows:
    s = locate.regions(r["split"])[r["filename"]][int(r["region_index"])]["shape_attributes"]
    xs, ys = s["all_points_x"], s["all_points_y"]
    r["cut"] = min(xs) <= LOW or min(ys) <= LOW or max(xs) >= HIGH or max(ys) >= HIGH
    r["frame"] = re.match(r"(_MG_\d+)_", r["filename"])[1]
g = defaultdict(list)
for r in rows:
    g[r["apple_id"], r["frame"]].append(r)

ripe_total = sum(r["label"] == "ripe" for r in rows)
multi = [v for v in g.values() if len(v) > 1]
with_ripe = [v for v in multi if any(r["label"] == "ripe" for r in v)]
conflict = [v for v in with_ripe if len({r["label"] for r in v}) > 1]
out = dict(tiles=len(rows), ripe_tiles=ripe_total, groups_ge2=len(multi), groups_with_ripe=len(with_ripe),
           conflicting_groups=len(conflict),
           ripe_tiles_in_conflicting_groups=sum(r["label"] == "ripe" for v in conflict for r in v))

# pair level: every pair of tiles of the same apple in the same frame, at least one labelled ripe
pairs = Counter()
for v in multi:
    for a, b in itertools.combinations(v, 2):
        if "ripe" not in (a["label"], b["label"]):
            continue
        kind = "both whole" if not (a["cut"] or b["cut"]) else "both cut" if a["cut"] and b["cut"] else "one cut"
        pairs[kind, a["label"] != b["label"]] += 1
out["pairs"] = {k: dict(pairs=pairs[k, False] + pairs[k, True], differ=pairs[k, True],
                        rate=round(pairs[k, True] / max(1, pairs[k, False] + pairs[k, True]), 3))
                for k in ("both whole", "one cut", "both cut")}
# all pairs incl. unripe-unripe (how often do any two tiles of the same apple+frame disagree)
allp = Counter((a["label"] != b["label"]) for v in multi for a, b in itertools.combinations(v, 2))
out["all_pairs"] = dict(pairs=sum(allp.values()), differ=allp[True], rate=round(allp[True] / sum(allp.values()), 3))
# which tile is called ripe in a "one cut" disagreement
side = Counter()
for v in multi:
    for a, b in itertools.combinations(v, 2):
        if a["label"] != b["label"] and a["cut"] != b["cut"]:
            whole = a if not a["cut"] else b
            side["whole tile is ripe" if whole["label"] == "ripe" else "cut tile is ripe"] += 1
out["one_cut_disagreements"] = dict(side)
# label share by cut status over all tiles of apples that have both labels
mixed = {k for k, v in g.items() if len({r["label"] for r in v}) > 1}
c = Counter((r["cut"], r["label"]) for k in mixed for r in g[k])
out["tiles_in_conflicting_groups"] = {("cut" if a else "whole") + "_" + b: n for (a, b), n in sorted(c.items())}
print(json.dumps(out, ensure_ascii=False, indent=1))
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
