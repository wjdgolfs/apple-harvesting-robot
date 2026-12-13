"""Compare actual issued points in old and screened video outputs on reviewed tracks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from video_model import HERE
from view_gate import ACTION


def read_video(path, gated):
    points, last_clear = {}, set()
    with path.open(encoding="utf-8") as stream:
        for i,line in enumerate(stream):
            frame = json.loads(line)
            if i != frame["frame"]:
                raise ValueError(f"Nonconsecutive frame in {path}")
            current = set()
            for apple in frame["apples"]:
                tid = apple["track"]
                xy = apple["xy_px"]
                if gated:
                    if apple["view_action"] == "propose":
                        current.add(tid)
                    if xy is not None and (tid not in current or tid not in last_clear):
                        raise ValueError(f"Point issued without two clear views at {path}:{i} #{tid}")
                points[i,tid] = xy is not None
            last_clear = current
    return points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--screened",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE/"view_video_evaluation.json")
    args = p.parse_args()
    labels = [json.loads(line) for line in (HERE/"view_labels.jsonl").read_text(encoding="utf-8").splitlines()]
    report,errors = defaultdict(Counter),[]
    for clip in sorted({r["clip"] for r in labels if r["split"]=="test"}):
        before = read_video(args.baseline/(clip+".jsonl"),False)
        after = read_video(args.screened/(clip+".jsonl"),True)
        if before.keys() != after.keys():
            raise ValueError(f"Mismatched input detections for {clip}")
        for r in (r for r in labels if r["clip"]==clip and r["split"]=="test"):
            k = r["frame"],r["track"]
            action = ACTION[r["label"]]
            report[action].update(total=1,before=int(before[k]),after=int(after[k]))
            if after[k] and action!="propose":
                errors.append(r)
    payload = dict(issued_by_visual_label=report,issued_errors=errors)
    args.out.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
