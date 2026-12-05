"""One label per apple: ripeness · diameter · weight, and the suction decision with the required suction force
(analysis venv).

Nothing upstream is recomputed:
- values, apple numbers and outlines: the same inputs as inline_labels_v2.py --videos
  (사과별_지름_예상무게_영상.csv from video_results.py, cache/merged_*.jsonl from detect_more.py,
  cache/sam_outlines_*.json from sam_outlines.py);
- suction point, --approach bottom (default, the team's support -> twist -> pull): 흡착점/bottom_approach.py on
  the same SAM outlines, in RGB mode: the calyx-side point under the fitted full outline, and a corridor below it
  that is blocked when another apple at a similar depth is in it (branches and leaves cannot be checked without
  depth). Each apple's estimated diameter sets its millimetre scale, and similar px/mm scales stand in for
  similar depth;
- suction point, --approach front (the earlier camera-facing decisions): 통합데모_개선본/흡착점/track_video.py
  run on the v4 small tracks (흡착점/영상결과/접근판정/*.jsonl, 검출재학습/preds/v4s/*.jsonl). The two track sets
  number apples differently, so they are joined per frame by detector-outline mask IoU >= 0.5, one to one
  (video_model.match_regions). Output names get the suffix _정면;
- suction force: 흡착점/suction_force.py from the apple's estimated weight. The label shows the holding force
  (유지: weight x (g + a) / friction x safety, to hold and carry the apple) and the detaching force (뜯기: the
  larger of the twist and pull phases, in brackets).

--layers 익음도,크기,흡착 chooses what the labels show (default: all three in one video).
--separate also writes one video per layer.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SUCTION = next(base / "통합데모_개선본/흡착점" for base in Path(__file__).resolve().parents
               if (base / "통합데모_개선본/흡착점/bottom_approach.py").is_file())
sys.path.extend([str(SUCTION.parent), str(SUCTION)])

from orchard_demo import OUT, TEST, WORK, font, load, prepare
from refine_foreground import image_at, refine
from render_demo import PALETTE, encoder
from inline_labels import HEIGHT, INK, TAG, WHITE, WIDTH, label_width, placement
from inline_labels_v2 import merged_records, tidy_all

from suction_force import SEQUENCES, Assumptions, describe, required  # noqa: E402
from video_model import crop_mask, match_regions  # noqa: E402
from bottom_approach import DEFAULT as BOTTOM, REASON_KO, plan_all_rgb  # noqa: E402

LAYERS = ("익음도", "크기", "흡착")
VIDEO = {("익음도", "크기", "흡착"): "사과옆_익음도_지름_무게_흡착_영상.mp4",
         ("익음도",): "사과옆_익음도_영상.mp4",
         ("크기",): "사과옆_지름_무게_영상.mp4",
         ("흡착",): "사과옆_흡착_흡입력_영상.mp4"}
CYAN = (53, 233, 219)
SOFT = (196, 208, 202)
AMBER = (255, 190, 92)
NOTE = font(15)
LINE = 22
STATES = ("후보", "보류(가림)", "확인 중", "재확인", "판정 없음")
BOTTOM_STATES = ("아래 후보", "아래 막힘(사과)", "아래 보류(윤곽 부족)", "아래 보류(화면 밖)")
CANDIDATE = {"후보", "아래 후보"}
BLOCKED = {"보류(가림)", "아래 막힘(사과)", "아래 막힘(영상 장애물)"}
PHASE = {"twist": "회전", "pull": "당김", "transfer": "이송"}


def bottom_state(result):
    if result is None or result["status"] == "hold" and result["reason"] == "too_little_outline":
        return "아래 보류(윤곽 부족)"
    if result["status"] == "candidate":
        return "아래 후보"
    if result["reason"] == "visible_lane_obstacle":
        return "아래 막힘(영상 장애물)"
    if result["reason"] == "uncertain_bottom_view":
        return "아래 보류(통로 재확인)"
    if result["status"] == "blocked":
        return "아래 막힘(사과)"
    return f"아래 보류({REASON_KO[result['reason']]})"


def state_of(s):
    if s is None:
        return "판정 없음"
    if s["status"] == "candidate":
        return "후보"
    if s.get("view_action") == "blocked":
        return "보류(가림)"
    if s.get("reason") == "await_consecutive_clear_view":
        return "확인 중"
    return "재확인"


def lines_for(row, state, force, layers):
    lines = []
    head = []
    if "익음도" in layers:
        head.append(row["ripeness"])
    if "크기" in layers:
        head.append(f"{float(row['diameter_mm']):.0f} mm · {float(row['weight_g']):.0f} g"
                    + ("*" if row["extrapolated"] == "True" else ""))
    if head:
        lines.append((" · ".join(head), WHITE))
    if "흡착" in layers:
        text = f"흡착 {state}"
        if force is not None:
            hold = force["transfer_phase_n"]
            text += f" · 유지 {hold:.1f} N" if hold < 10 else f" · 유지 {hold:.0f} N"
            detach = {k: force[f"{k}_phase_n"] for k in ("twist", "pull") if f"{k}_phase_n" in force}
            if detach:
                phase = max(detach, key=detach.get)
                text += f" · 뜯기 {detach[phase]:.0f} N({PHASE[phase]})"
            text += "" if force["within_supply"] else "!"
        lines.append((text, CYAN if state in CANDIDATE else SOFT))
    return lines


def accent(row, state, layers):
    if "익음도" in layers:
        return PALETTE[row["ripeness"]]
    if "흡착" in layers:
        return CYAN if state in CANDIDATE else (AMBER if state in BLOCKED else SOFT)
    return (226, 232, 228)


def footer_lines(layers, a, approach="bottom", screen_bottom=False):
    lines = []
    if "익음도" in layers or "크기" in layers:
        parts = [p for p, on in (("익음도", "익음도" in layers), ("지름 · 예상 무게", "크기" in layers)) if on]
        text = " · ".join(parts) + "   |   후지 사진으로 학습한 추정"
        if "크기" in layers:
            text += ", 지름은 깊이 없이 색·모양으로   |   * 무게식 범위 밖"
        lines.append(text)
    if "흡착" in layers:
        if a.detach == "support_twist_pull":
            rule = (f"받치고 → 돌리고 → 당기기   |   뜯기 = 회전·당김 중 큰 값: 회전 = 꼭지 {a.twist_nm:g} N·m ÷ "
                    f"(마찰 {a.friction:g} × 컵 반지름), 당김 = {a.detach_n:g} N - 무게")
        elif a.detach == "side_pull":
            rule = f"옆에서 당기기   |   뜯기 = 꼭지 {a.detach_n:g} N + 무게 ÷ 마찰 {a.friction:g}"
        else:
            rule = "다른 장치가 분리   |   흡착은 붙잡고 옮기기만"
        if approach == "bottom":
            lines.append(f"▲ = 아래(꽃받침 쪽)에서 받칠 점, 꼭지 축은 수직으로 가정   |   상자 = 아래 {BOTTOM.corridor_mm:g} × "
                         f"{BOTTOM.corridor_length_mm:g} mm 통로, 같은 거리로 보이는 다른 사과가 있으면 막힘 (깊이가 없어 가지·잎은 확인 못 함)")
            if screen_bottom:
                lines[-1] = "▲ = 아래 접근 후보   |   상자 = 추정 통로   |   RGB 실험 모델로 장애물·재관측 판정, 실제 깊이 미측정"
            lines.append(rule)
        else:
            lines.append("흡착 점 = 지금 시점의 접촉 후보   |   " + rule)
        lines.append(f"유지 = 무게 × (g + {a.accel_ms2:g} m/s²) ÷ 마찰 {a.friction:g} (붙잡고 옮길 때)   |   모두 × 안전계수 {a.safety:g}   |   "
                     f"! = {a.cup_mm:g} mm 컵, -{a.supply_kpa:g} kPa 이론 한계 {a.capacity_n:.0f} N 초과   |   컵·진공도는 가정")
    return lines


def draw(rgb, items, previous, layers, footer, credit):
    """items: (row, outline, state, suction point, force, corridor box or None)."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for row, cs, state, *_ in items:
        for c in cs:
            cv2.fillPoly(mask, [c], 1)
        cv2.polylines(rgb, cs, True, INK, 4, cv2.LINE_AA)
        cv2.polylines(rgb, cs, True, accent(row, state, layers), 2, cv2.LINE_AA)
    if "흡착" in layers:
        for _, _, state, xy, _, lane in items:
            if lane is not None:
                x0, y0, x1, y1 = (int(round(v)) for v in lane)
                tone = CYAN if state in CANDIDATE else AMBER
                cv2.rectangle(rgb, (x0, y0), (x1, y1), INK, 3, cv2.LINE_AA)
                cv2.rectangle(rgb, (x0, y0), (x1, y1), tone, 1, cv2.LINE_AA)
            if xy is not None and state == "아래 후보":
                x, y = (int(round(v)) for v in xy)
                tri = np.array([(x, y - 1), (x - 7, y + 11), (x + 7, y + 11)], np.int32)
                cv2.fillPoly(rgb, [tri], CYAN, cv2.LINE_AA)
                cv2.polylines(rgb, [tri], True, INK, 2, cv2.LINE_AA)
            elif xy is not None and state == "후보":
                p = tuple(int(v) for v in xy)
                cv2.circle(rgb, p, 8, INK, -1, cv2.LINE_AA)
                cv2.circle(rgb, p, 6, CYAN, -1, cv2.LINE_AA)
                cv2.circle(rgb, p, 2, WHITE, -1, cv2.LINE_AA)
    integral = cv2.integral(mask)
    boxes, tags, offsets = [], [], {}
    for row, cs, state, _, force, _ in sorted(items, key=lambda item: int(item[0]["id"])):
        lines = lines_for(row, state, force, layers)
        w, h = max(label_width(t) for t, _ in lines), 4 + LINE * len(lines)
        points = np.concatenate(cs).reshape(-1, 2)
        x, y, bw, bh = cv2.boundingRect(points)
        l, t = placement((x, y, bw, bh), w, h, boxes, integral, previous.get(row["id"]))
        boxes.append((l, t, l + w, t + h))
        offsets[row["id"]] = (l - x - bw / 2, t - y - bh / 2)
        edge = np.clip(points, (l, t), (l + w, t + h))
        i = np.square(points - edge).sum(axis=1).argmin()
        col = accent(row, state, layers)
        a, b = tuple(int(v) for v in points[i]), tuple(int(v) for v in edge[i])
        if np.hypot(a[0] - b[0], a[1] - b[1]) > 3:
            cv2.line(rgb, a, b, INK, 4, cv2.LINE_AA)
            cv2.line(rgb, a, b, col, 2, cv2.LINE_AA)
        cv2.circle(rgb, a, 4, INK, -1, cv2.LINE_AA)
        cv2.circle(rgb, a, 3, col, -1, cv2.LINE_AA)
        tags.append((lines, l, t, w, h, col))
    foot = 12 + 22 * len(footer)
    canvas = Image.new("RGB", (WIDTH, HEIGHT + foot), INK)
    canvas.paste(Image.fromarray(rgb), (0, 0))
    d = ImageDraw.Draw(canvas)
    for lines, l, t, w, h, col in tags:
        d.rounded_rectangle((l, t, l + w, t + h), radius=5, fill=INK, outline=col, width=1)
        d.rounded_rectangle((l + 3, t + 4, l + 5, t + h - 4), radius=1, fill=col)
        for j, (text, fill) in enumerate(lines):
            d.text((l + 10, t + 2 + LINE * j + LINE / 2), text, font=TAG, fill=fill, anchor="lm")
    for j, text in enumerate(footer):
        d.text((15, HEIGHT + 6 + 22 * j + 11), text, font=NOTE, fill=WHITE, anchor="lm")
    d.text((WIDTH - 15, HEIGHT + 6 + 11), credit, font=NOTE, fill=(197, 212, 204), anchor="rm")
    return canvas, offsets


def rows_by_frame(path):
    frames = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        frames[r["frame"]].append(r)
    return frames


def suction_by_frame(name):
    out = {}
    for line in (SUCTION / "영상결과" / "접근판정" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["frame"]] = {a["track"]: a for a in r["apples"]}
    return out


def join(rows_k, tracks, v4s_rows, shape):
    """Labelled apple index -> v4 small track number, by detector outline IoU >= 0.5."""
    a = [(i, crop_mask(tracks[int(row["id"])]["raw"], shape)) for i, row in enumerate(rows_k)]
    b = [(r["track"], crop_mask(r["contours"], shape)) for r in v4s_rows]
    a = [(i, m) for i, m in a if m is not None]
    b = [(t, m) for t, m in b if m is not None]
    pairs = match_regions([m for _, m in a], [m for _, m in b])
    return {a[i][0]: b[j][0] for i, j in pairs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", default="익음도,크기,흡착", help="comma-separated subset of 익음도,크기,흡착")
    parser.add_argument("--separate", action="store_true", help="also write one video per layer")
    parser.add_argument("--scenes", nargs="*", default=list(TEST) + ["friend_t1"])
    parser.add_argument("--detach", choices=SEQUENCES, default="support_twist_pull")
    parser.add_argument("--cup-mm", type=float, default=30.0)
    parser.add_argument("--supply-kpa", type=float, default=65.0)
    parser.add_argument("--friction", type=float, default=0.5)
    parser.add_argument("--tag", default="", help="suffix for output file names, e.g. _33mm")
    parser.add_argument("--approach", choices=("bottom", "front"), default="bottom",
                        help="bottom: cup from below on the calyx side (team method); front: camera-facing point (_정면)")
    parser.add_argument("--screen-bottom",action="store_true",help="Experimental RGB corridor model; adds _RGB실험 to output names")
    args = parser.parse_args()
    lane_model = None
    if args.screen_bottom:
        if args.approach != "bottom":
            parser.error("--screen-bottom requires --approach bottom")
        import joblib
        from bottom_video_gate import apply_view_check
        lane_model = joblib.load(SUCTION / "bottom_video_gate.joblib")
        args.tag += "_RGB실험"
    if args.approach == "front":
        args.tag += "_정면"
    states = BOTTOM_STATES if args.approach == "bottom" else STATES
    if args.screen_bottom:
        states += ("아래 막힘(영상 장애물)", "아래 보류(통로 재확인)")
    a = Assumptions(cup_mm=args.cup_mm, supply_kpa=args.supply_kpa, friction=args.friction, detach=args.detach)
    chosen = tuple(x for x in LAYERS if x in args.layers.split(","))
    if not chosen or set(args.layers.split(",")) - set(LAYERS):
        parser.error("--layers takes 익음도, 크기, 흡착")
    outputs = [chosen] + ([(x,) for x in LAYERS if (x,) != chosen] if args.separate else [])
    names = {lay: VIDEO.get(lay, "사과옆_" + "_".join(lay) + "_영상.mp4").replace(".mp4", f"{args.tag}.mp4") for lay in outputs}

    values = defaultdict(list)
    with (OUT / "사과별_지름_예상무게_영상.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            values[row["source"], int(row["frame"])].append(row)
    sam_lines = {}
    for name in args.scenes:
        sam_lines.update(load(OUT / "cache" / f"sam_outlines_{name}.json"))

    per_apple = {}
    counts = defaultdict(Counter)
    with ExitStack() as stack:
        streams = {}
        for lay in outputs:
            footer = footer_lines(lay, a, args.approach, args.screen_bottom)
            streams[lay] = (stack.enter_context(encoder(names[lay], WIDTH, HEIGHT + 12 + 22 * len(footer))), footer)
        for name in args.scenes:
            frames = prepare(merged_records(name, "v4s"))
            v4s = rows_by_frame(WORK / "preds" / "v4s" / f"{name}.jsonl")
            suction = suction_by_frame(name) if args.approach == "front" else None
            meta = load(WORK / "segments" / f"{name}.json")
            n, fps = meta["frames"], meta["fps"]
            if suction is not None and len(suction) != n:
                raise ValueError(f"{name}: suction results cover {len(suction)} of {n} frames")
            repeats = np.bincount(np.minimum(n - 1, np.floor(np.arange(round(n * 30 / fps)) * fps / 30 + 1e-7).astype(int)), minlength=n)
            credit = "팀원 촬영 영상" if name.startswith("friend") else f"Pixabay {name.split('_')[0]}"
            previous = {lay: {} for lay in outputs}
            for k in range(n):
                bgr = image_at(name, k)
                tracks = {p["track"]: p for p in frames[k]}
                rows_k = values[name, k]
                keys = [f"{name}/{k}/{int(row['id'])}" for row in rows_k]
                if all(key in sam_lines for key in keys):
                    outlines = [[np.asarray(c, np.int32) for c in sam_lines[key]] for key in keys]
                else:  # same fallback as inline_labels_v2.py
                    outlines = tidy_all([refine(bgr, tracks[int(row["id"])]["smooth"]) for row in rows_k], bgr.shape[:2])
                    outlines = [[np.asarray(c, np.int32) for c in sam_lines[key]] if key in sam_lines else o
                                for key, o in zip(keys, outlines)]
                if args.approach == "front":
                    link = join(rows_k, tracks, v4s.get(k, []), bgr.shape)
                else:
                    regions = [crop_mask(cs, bgr.shape) for cs in outlines]
                    planned = plan_all_rgb(regions, bgr.shape[:2], [float(r["diameter_mm"]) for r in rows_k], s=BOTTOM)
                    if lane_model is not None:
                        apply_view_check(bgr, planned, lane_model)
                items = []
                for i, (row, cs) in enumerate(zip(rows_k, outlines)):
                    force = required(float(row["weight_g"]), a)
                    lane = None
                    if args.approach == "front":
                        s = suction[k].get(link[i]) if i in link else None
                        state = state_of(s)
                        xy = s["xy_px"] if s is not None and state == "후보" else None
                    else:
                        result = planned[i]
                        state = bottom_state(result)
                        xy = result["xy_px"] if state == "아래 후보" else None
                        if result is not None and result.get("corridor") and state != "아래 보류(화면 밖)":
                            lane = result["corridor"]["box_px"]
                    items.append((row, cs, state, xy, force, lane))
                    counts[name][state] += 1
                    apple = per_apple.setdefault((name, row["id"]), dict(
                        source=name, id=int(row["id"]), ripeness=row["ripeness"],
                        diameter_mm=float(row["diameter_mm"]), weight_g=float(row["weight_g"]),
                        weight_extrapolated=row["extrapolated"] == "True",
                        force_from_low_weight_n=(required(float(row["weight_from_low_d"]), a) or {}).get("required_force_n"),
                        force_from_high_weight_n=(required(float(row["weight_from_high_d"]), a) or {}).get("required_force_n"),
                        **(force or {}), frames=0, **{f"frames_{x}": 0 for x in states}))
                    apple["frames"] += 1
                    apple[f"frames_{state}"] += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for lay in outputs:
                    stream, footer = streams[lay]
                    canvas, previous[lay] = draw(rgb.copy(), items, previous[lay], lay, footer, credit)
                    if k == n // 2:
                        canvas.save(OUT / f"통합라벨_{'_'.join(lay)}_{name.split('_')[0]}{args.tag}.jpg", quality=93)
                    stream.write(canvas.tobytes() * int(repeats[k]))
            print(name, dict(counts[name]), flush=True)

    rows = sorted(per_apple.values(), key=lambda r: (r["source"], r["id"]))
    with (OUT / f"사과별_흡입력_영상{args.tag}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        approach=args.approach,
        experimental_bottom_screen=args.screen_bottom,
        bottom_settings=None if args.approach == "front" else {k: v for k, v in vars(BOTTOM).items()},
        assumptions=describe(a),
        videos=[names[lay] for lay in outputs],
        observations={name: dict(total=sum(c.values()), **c) for name, c in counts.items()},
        apples={name: dict(count=sum(r["source"] == name for r in rows),
                           within_supply=sum(r["source"] == name and r["within_supply"] for r in rows),
                           ever_candidate=sum(r["source"] == name and r[f"frames_{states[0]}"] > 0 for r in rows),
                           required_force_n=[round(min(r["required_force_n"] for r in rows if r["source"] == name), 1),
                                             round(max(r["required_force_n"] for r in rows if r["source"] == name), 1)],
                           hold_force_n=[round(min(r["transfer_phase_n"] for r in rows if r["source"] == name), 1),
                                         round(max(r["transfer_phase_n"] for r in rows if r["source"] == name), 1)])
                for name in args.scenes})
    (OUT / f"통합라벨_요약{args.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
