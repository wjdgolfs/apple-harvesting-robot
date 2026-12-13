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
--style dot (default since 12/5): the corridor boxes and labels, with a ringed dot on the apple at the bottom
point (cyan candidate, amber blocked) drawn above the labels. --style box is the earlier drawing with a small
triangle (output names get _상자표시).
--order ripe (12/5, _순서): ripe apples that can be picked get a number badge in picking order; every apple keeps
its label. Picking order: among apples whose corridor is clear (or partly below the picture but clear in
the visible part), the nearest first; an apple blocked by other apples becomes pickable once those are picked
(picking_sequence). Only 익음 apples are picked. Without depth, nearness is the apple's on-screen
scale (px per mm = fitted radius / half its estimated diameter, from bottom_approach), as a running median per
apple so the numbers stay put. Unripe apples are never picked; they keep their label (ripeness, size, weight)
with '따지 않음 (미숙)' instead of a suction line, and no point or corridor. Ripe apples without a number show
their own suction state.
The default support/twist/pull mode matches automatic v4x landmarks to the measured apple masks, checks local
appearance for shadows, and withholds the point when evidence is missing. Only ripe apples with a stable
landmark and clear projected support corridor receive an order number. --bottom-only selects the geometric mode.
--approach both (12/13, output names get _악와옆면): one cup position per apple, no corridor check. When the automatic
landmark confirms a visible calyx basin (악와부), the cup circle is centred on it (support from below -> twist about
the stem axis -> pull, as Tevel EP 3 881 669 Figs. 7A-7B); otherwise the side rule of --approach side picks the
camera-facing point (Figs. 5A-6, side twist and pull). Space below or in front of the apple is not judged. Ripe
apples with either cup position are numbered nearest first.
--style clear (12/5, output names get _새표시): the bottom point is a large ringed dot with an arrow from below
(cyan = candidate, amber = blocked by an apple below), drawn on top of the labels and kept free by the label
placement; corridor boxes are not drawn; the label's suction line is short and the detaching force, which is the
same for every apple (twist phase), moves to the footer.
"""
import argparse
import csv
import json
import sys
import math
from collections import Counter, defaultdict, deque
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
from bottom_approach import DEFAULT as BOTTOM, REASON_KO, paint, plan_all_rgb  # noqa: E402
from calyx_fusion import ScenePoints

LAYERS = ("익음도", "크기", "흡착")
VIDEO = {("익음도", "크기", "흡착"): "사과옆_익음도_지름_무게_흡착_영상.mp4",
         ("익음도",): "사과옆_익음도_영상.mp4",
         ("크기",): "사과옆_지름_무게_영상.mp4",
         ("흡착",): "사과옆_흡착_흡입력_영상.mp4"}
CYAN = (53, 233, 219)
SOFT = (196, 208, 202)
AMBER = (255, 190, 92)
NOTE = font(15)
BADGE = font(18)
LINE = 22
STATES = ("후보", "보류(가림)", "확인 중", "재확인", "판정 없음")
BOTTOM_STATES = ("아래 후보", "아래 막힘(사과)", "아래 보류(윤곽 부족)", "아래 보류(화면 밖)")
CALYX = "악와부 확인 · 통로 후보"
HOLD = "보류(악와부 미확인)"
# Side approach (--approach side, Tevel EP 3 881 669 Figs. 5A-6): states of the cup point on the camera-facing side.
SIDE_OK = "옆면 후보"
SIDE_TILT = "보류(경사면)"
SIDE_CALYX = "보류(악와부 위치)"
SIDE_SMALL = "보류(마스크 작음)"
SIDE_STATES = (SIDE_OK, "보류(가림)", SIDE_TILT, SIDE_CALYX, SIDE_SMALL)
FRONTAL_SIN = math.sin(math.radians(35))  # same frontal rule as the photo suction model (normalised radius <= sin 35 deg)
CALYX_MARGIN_MM = 5.0
# Combined approach (--approach both): cup on the confirmed calyx basin if one is visible, else on the side.
CALYX_CUP = "악와부 후보"
BOTH_STATES = (CALYX_CUP, SIDE_OK, "보류(가림)", SIDE_TILT, SIDE_SMALL)
PINK = (236, 72, 153)
CANDIDATE = {"후보", "아래 후보", CALYX, SIDE_OK, CALYX_CUP}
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


def side_point(region, res, scale, cup_mm, landmark):
    """Cup point for the side approach. The cup circle must lie inside the visible segmentation mask (leaves and
    apples in front are already cut out of it), its centre must lie within 35 degrees of the camera-facing pole
    (distance from the fitted circle centre <= sin 35 deg x radius), and it must not cover a confirmed calyx basin.
    The allowed point nearest the fitted centre is used. Returns (state, xy, cup radius in px)."""
    if region is None or res is None or not res.get("circle_px") or not scale:
        return SIDE_SMALL, None, None
    (left, top), mask = region
    r_cup = cup_mm / 2 * scale
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    ok = dist >= r_cup + 1
    if not ok.any():
        return "보류(가림)", None, r_cup
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    xx, yy = xx + left, yy + top
    if landmark is not None:
        ok &= np.hypot(xx - landmark[0], yy - landmark[1]) >= r_cup + CALYX_MARGIN_MM * scale
        if not ok.any():
            return SIDE_CALYX, None, r_cup
    cx, cy, radius = res["circle_px"]
    d = np.hypot(xx - cx, yy - cy)
    front = ok & (d <= FRONTAL_SIN * radius)
    if not front.any():
        return SIDE_TILT, None, r_cup
    y, x = np.unravel_index(np.argmin(np.where(front, d, np.inf)), d.shape)
    return SIDE_OK, (float(xx[y, x]), float(yy[y, x])), r_cup


def both_point(region, res, scale, cup_mm, landmark):
    """--approach both: the cup circle centred on a confirmed calyx basin when there is one (the cup lip is meant to
    rest on the skin around the basin, so the basin sits inside the cup), otherwise side_point without a basin.
    Returns (state, xy, cup radius in px, mode)."""
    if landmark is not None and scale:
        return CALYX_CUP, (float(landmark[0]), float(landmark[1])), cup_mm / 2 * scale, "악와"
    state, xy, r_cup = side_point(region, res, scale, cup_mm, None)
    return state, xy, r_cup, "옆면"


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


DOT_LEGEND = (f"● = 아래(꽃받침 쪽)에서 받칠 점: 하늘색 가능 · 주황 막힘   |   상자 = 아래 {BOTTOM.corridor_mm:g} × "
              f"{BOTTOM.corridor_length_mm:g} mm 통로, 같은 거리로 보이는 다른 사과가 있으면 막힘 (가지·잎은 확인 못 함)")
CALYX_LEGEND = (f"고리 = 보이는 악와부(꽃받침 오목) 중심 · 하늘색은 통로 후보, 주황은 막힘·보류   |   "
                f"상자 = 점 아래 {BOTTOM.corridor_mm:g} × {BOTTOM.corridor_length_mm:g} mm 추정 통로 · 가지·잎의 깊이 미확인")
SHORT = {"아래 후보": "흡착 가능 ↑", "아래 막힘(사과)": "흡착 막힘 (아래에 사과)",
         "아래 보류(화면 밖)": "흡착 보류 (아래가 화면 밖)", "아래 보류(윤곽 부족)": "흡착 보류 (윤곽 부족)"}


def lines_for_clear(row, state, force, layers):
    """--style clear: same first line; the suction line keeps only the decision and, for candidates, the holding force."""
    lines = [x for x in lines_for(row, state, None, tuple(l for l in layers if l != "흡착"))]
    if "흡착" in layers:
        text = SHORT.get(state, f"흡착 {state}")
        if state in CANDIDATE and force is not None:
            hold = force["transfer_phase_n"]
            text += f" · 유지 {hold:.1f} N" if hold < 10 else f" · 유지 {hold:.0f} N"
        lines.append((text, CYAN if state in CANDIDATE else SOFT))
    return lines


def blockers_of(i, planned, regions):
    """Apples that block apple i's corridor, by the planner's own RGB rule: another apple at a similar px/mm scale
    (fruit_size_ratio) covering >= blocked_fraction of the corridor box (the part inside the picture)."""
    res = planned[i]
    sc = res.get("px_per_mm")
    if not sc or not res.get("corridor"):
        return set()
    x0f, y0f, x1f, y1f = res["corridor"]["box_px"]
    total = max(1.0, (x1f - x0f) * (y1f - y0f))
    box = (int(np.clip(np.floor(x0f), 0, WIDTH)), int(np.clip(np.floor(y0f), 0, HEIGHT)),
           int(np.clip(np.ceil(x1f), 0, WIDTH)), int(np.clip(np.ceil(y1f), 0, HEIGHT)))
    if box[2] <= box[0] or box[3] <= box[1]:
        return set()
    own = paint([regions[i]], box)
    low, high = BOTTOM.fruit_size_ratio
    out = set()
    for j, other in enumerate(planned):
        if j == i or other is None or regions[j] is None or not other.get("px_per_mm"):
            continue
        if low <= other["px_per_mm"] / sc <= high and (paint([regions[j]], box) & ~own).sum() / total >= BOTTOM.blocked_fraction:
            out.add(j)
    return out


def picking_sequence(items, planned, regions, scale_hist, mode):
    """Numbers in picking order for one frame. An apple can be picked when its corridor is clear, or when every apple
    blocking it has already been picked; among those, the nearest (largest running-median px/mm) goes first.
    A corridor partly below the picture (상태 '아래 보류(화면 밖)', under 95% outside) is judged on its visible part.
    Only 익음 apples are picked; a ripe apple blocked by an unripe one stays unnumbered."""
    kinds, blockers, note = {}, {}, {}
    for i, (row, _, state, *_) in enumerate(items):
        res = planned[i]
        if res is None or not res.get("corridor") or not res.get("xy_px"):
            continue
        lane = res["corridor"]
        if state == "아래 후보":
            kinds[i] = "free"
        elif state == "아래 막힘(사과)":
            kinds[i] = "blocked"
        elif state == "아래 보류(화면 밖)" and lane["outside_fraction"] < 0.95:
            kinds[i] = "blocked" if lane["fruit_fraction"] >= BOTTOM.blocked_fraction else "free"
            note[i] = "아래 일부 화면 밖"
        if kinds.get(i) == "blocked":
            blockers[i] = blockers_of(i, planned, regions)

    def wanted(i):
        return items[i][0]["ripeness"] == "익음"

    def nearness(i):
        h = scale_hist[items[i][0]["id"]]
        return float(np.median(h)) if h else 0.0

    numbers, after = {}, {}
    while True:
        ready = [i for i in kinds if wanted(i) and i not in numbers
                 and (kinds[i] == "free" or (blockers[i] and all(b in numbers for b in blockers[i])))]
        if not ready:
            break
        i = max(ready, key=nearness)
        numbers[i] = len(numbers) + 1
        if kinds[i] == "blocked":
            after[i] = sorted(numbers[b] for b in blockers[i])
    return numbers, after, {i: n for i, n in note.items() if i in numbers}, kinds


def detach_text(forces):
    """Detaching force of all apples (larger of twist and pull), one value when they agree."""
    vals = [max(f.get("twist_phase_n", 0), f.get("pull_phase_n", 0)) for f in forces if f]
    lo, hi = round(min(vals)), round(max(vals))
    return f"{lo} N" if lo == hi else f"{lo}~{hi} N"


def lines_for(row, state, force, layers):
    lines = []
    head = []
    if "익음도" in layers:
        head.append(row["ripeness"])
    if "크기" in layers:
        head.append(f"{float(row['diameter_mm']):.0f} mm · {float(row['weight_g']):.0f} g"
                    + ("*" if row["extrapolated"] == "True" else ""))
    if "order" in row:
        head.insert(0, f"{row['order']}번")
    if head:
        lines.append((" · ".join(head), WHITE))
    if "흡착" in layers and "skip" in row:
        lines.append((row["skip"], SOFT))
        return lines
    if "흡착" in layers:
        text = f"흡착 {state}"
        if "after" in row:
            text = f"흡착 {'·'.join(map(str, row['after']))}번 딴 뒤 가능"
        elif "note" in row:
            text += f" ({row['note']})"
        if force is not None:
            hold = force["transfer_phase_n"]
            text += f" · 유지 {hold:.1f} N" if hold < 10 else f" · 유지 {hold:.0f} N"
            detach = {k: force[f"{k}_phase_n"] for k in ("twist", "pull") if f"{k}_phase_n" in force}
            if detach:
                phase = max(detach, key=detach.get)
                text += f" · 뜯기 {detach[phase]:.0f} N({PHASE[phase]})"
            text += "" if force["within_supply"] else "!"
        lines.append((text, CYAN if state in CANDIDATE or "after" in row else SOFT))
    return lines


def accent(row, state, layers):
    if "익음도" in layers:
        return PALETTE[row["ripeness"]]
    if "흡착" in layers:
        return CYAN if state in CANDIDATE else (AMBER if state in BLOCKED else SOFT)
    return (226, 232, 228)


def footer_lines_clear(layers, a, detach):
    """--style clear footer (bottom approach only)."""
    lines = footer_lines(tuple(l for l in layers if l != "흡착"), a)
    if "흡착" in layers:
        lines.append(f"●↑ = 아래(꽃받침 쪽)에서 컵으로 받칠 점: 하늘색 가능 · 주황 막힘(바로 아래 {BOTTOM.corridor_mm:g} × "
                     f"{BOTTOM.corridor_length_mm:g} mm에 비슷한 거리의 다른 사과)   |   꼭지 축 수직 가정, 깊이가 없어 가지·잎은 확인 못 함")
        lines.append(f"받치고 → 돌리고 → 당기기   |   뜯기는 모든 사과 {detach}(회전 단계: 꼭지 {a.twist_nm:g} N·m ÷ (마찰 "
                     f"{a.friction:g} × 컵 반지름)) × 안전계수 {a.safety:g}")
        lines.append(f"유지 = 무게 × (g + {a.accel_ms2:g} m/s²) ÷ 마찰 {a.friction:g} × {a.safety:g} (붙잡고 옮길 때)   |   "
                     f"{a.cup_mm:g} mm 컵 · -{a.supply_kpa:g} kPa 이론 한계 {a.capacity_n:.0f} N   |   컵·진공도는 가정")
    return lines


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
        elif a.detach == "side_twist_pull":
            rule = (f"옆면 흡착 → 팔 축으로 회전 → 수평으로 당기기   |   뜯기 = 회전·당김 중 큰 값: 회전 = 꼭지 {a.twist_nm:g} N·m ÷ "
                    f"(마찰 {a.friction:g} × 컵 반지름), 당김 = {a.detach_n:g} N + 무게 ÷ 마찰")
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
        elif approach == "side":
            lines.append(f"원 = {a.cup_mm:g} mm 흡착컵 자리: 세그멘테이션 마스크 안 · 사과 중심 쪽(곡면 기울기 35° 이내) · "
                         f"악와부와 겹치지 않게   |   카메라 쪽에서 접근 (Tevel 특허 도 5–6)")
            lines.append(rule)
        else:
            lines.append("흡착 점 = 지금 시점의 접촉 후보   |   " + rule)
        lines.append(f"유지 = 무게 × (g + {a.accel_ms2:g} m/s²) ÷ 마찰 {a.friction:g} (붙잡고 옮길 때)   |   모두 × 안전계수 {a.safety:g}   |   "
                     f"! = {a.cup_mm:g} mm 컵, -{a.supply_kpa:g} kPa 이론 한계 {a.capacity_n:.0f} N 초과   |   컵·진공도는 가정")
    return lines


def footer_lines_both(layers, a):
    """--approach both footer: which cup position, the two detaching rules, and that no corridor is judged."""
    lines = footer_lines(tuple(l for l in layers if l != "흡착"), a)
    if "흡착" in layers:
        lines.append(f"분홍 원 = 악와부가 보이면 그 중심에 {a.cup_mm:g} mm 컵: 아래에서 받치고 → 꼭지 축으로 회전 → 당기기 "
                     f"(Tevel 특허 도 7)")
        lines.append(f"하늘색 원 = 악와부가 안 보이면 옆면 중심 쪽(곡면 기울기 35° 이내, 마스크 안): 옆면 흡착 → 회전 → 당기기 "
                     f"(도 5–6)   |   통로는 판정하지 않음")
        lines.append(f"뜯기 = 회전·당김 중 큰 값: 회전 = 꼭지 {a.twist_nm:g} N·m ÷ (마찰 {a.friction:g} × 컵 반지름), "
                     f"당김 = 악와부 {a.detach_n:g} N - 무게 · 옆면 {a.detach_n:g} N + 무게 ÷ 마찰")
        lines.append(f"유지 = 무게 × (g + {a.accel_ms2:g} m/s²) ÷ 마찰 {a.friction:g}   |   모두 × 안전계수 {a.safety:g}   |   "
                     f"! = {a.cup_mm:g} mm 컵, -{a.supply_kpa:g} kPa 이론 한계 {a.capacity_n:.0f} N 초과   |   컵·진공도는 가정")
    return lines


def draw_marker(d, xy, state, arrow=True):
    """--style clear/dot: ringed dot at the bottom point; with arrow, candidates also get an arrow from below."""
    x, y = (int(round(v)) for v in xy)
    if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
        return
    col = CYAN if state in CANDIDATE else AMBER
    if arrow and state in CANDIDATE and y + 23 < HEIGHT:  # the arrow stays inside the picture, never on the footer
        end = min(y + 40, HEIGHT - 1)
        d.line((x, end, x, y + 18), fill=INK, width=7)
        d.line((x, end, x, y + 18), fill=WHITE, width=3)
        d.polygon([(x, y + 11), (x - 8, y + 23), (x + 8, y + 23)], fill=WHITE, outline=INK, width=2)
    for r, fill in ((10, INK), (8, WHITE), (6, col)):
        d.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def draw(rgb, items, previous, layers, footer, credit, style="box"):
    """items: (row, outline, state, suction point, force, corridor box or None)."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for row, cs, state, *_ in items:
        for c in cs:
            cv2.fillPoly(mask, [c], 1)
        cv2.polylines(rgb, cs, True, INK, 4, cv2.LINE_AA)
        cv2.polylines(rgb, cs, True, accent(row, state, layers), 2, cv2.LINE_AA)
    markers = []
    side_marks = []
    if "흡착" in layers and style == "side":
        for row, _, state, xy, _, _ in items:
            if xy is not None and row.get("cup_r_px"):
                x, y, r = int(round(xy[0])), int(round(xy[1])), float(row["cup_r_px"])
                side_marks.append((x, y, r, PINK if row.get("cup_mode") == "악와" else CYAN))
                cv2.circle(mask, (x, y), int(r) + 4, 1, -1)  # keep labels off the cup circle
    elif "흡착" in layers and style == "clear":
        for _, _, state, xy, _, _ in items:
            if xy is not None and state in CANDIDATE | BLOCKED:
                x, y = (int(round(v)) for v in xy)
                markers.append((xy, state))
                cv2.circle(mask, (x, y), 14, 1, -1)  # keep labels off the point and its arrow
                if state in CANDIDATE:
                    cv2.rectangle(mask, (x - 9, y), (x + 9, y + 42), 1, -1)
    elif "흡착" in layers:
        for _, _, state, xy, _, lane in items:
            if lane is not None:
                x0, y0, x1, y1 = (int(round(v)) for v in lane)
                tone = CYAN if state in CANDIDATE else AMBER
                cv2.rectangle(rgb, (x0, y0), (x1, y1), INK, 3, cv2.LINE_AA)
                cv2.rectangle(rgb, (x0, y0), (x1, y1), tone, 1, cv2.LINE_AA)
            if xy is not None and (style == "landmark" or (style == "dot" and state in CANDIDATE | BLOCKED)):
                x, y = (int(round(v)) for v in xy)
                markers.append((xy, state))
                cv2.circle(mask, (x, y), 12, 1, -1)  # keep labels off the point
            elif xy is not None and state == "아래 후보":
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
        lines = (lines_for_clear if style == "clear" else lines_for)(row, state, force, layers)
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
    for xy, state in markers:
        if style == "landmark":
            x,y=xy
            for radius,color,width in [(8,INK,4),(7,CYAN if state==CALYX else AMBER,2)]:
                d.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=width)
        else:
            draw_marker(d, xy, state, arrow=style == "clear")
    for x, y, r, tone in side_marks:
        d.ellipse((x - r, y - r, x + r, y + r), outline=INK, width=5)
        d.ellipse((x - r, y - r, x + r, y + r), outline=tone, width=2)
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=tone, outline=INK, width=1)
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
    parser.add_argument("--cup-mm", type=float, default=40.0,
                        help="cup contact diameter; 40 mm = team assumption from 12/7 (Tevel cup estimated from a photo ratio and patent WO2022229958; the 30 mm used before was the suction-point experiment's own guess)")
    parser.add_argument("--supply-kpa", type=float, default=65.0)
    parser.add_argument("--friction", type=float, default=0.5)
    parser.add_argument("--tag", default="", help="suffix for output file names, e.g. _33mm")
    parser.add_argument("--approach", choices=("bottom", "front", "side", "both"), default="bottom",
                        help="bottom: cup from below on the calyx side (team method); front: camera-facing point (_정면); "
                             "both: cup on a confirmed calyx basin, else on the side, no corridor check (_악와옆면)")
    parser.add_argument("--screen-bottom",action="store_true",help="Experimental RGB corridor model; adds _RGB실험 to output names")
    parser.add_argument("--bottom-only", action="store_true",
                        help="always use the bottom point, ignoring a visible calyx hollow (the default uses "
                             "cache/calyx_<scene>.json from calyx_video.py); adds _아래끝")
    parser.add_argument("--calyx-results", type=Path, default=SUCTION/"영상결과/학습_흡착중심",
                        help="raw automatic predict_calyx_video.py JSONL and corresponding JSON summaries")
    parser.add_argument("--point-tracks", type=Path, default=WORK/"preds/v4x", help="track files used for the landmarks")
    parser.add_argument("--skip-unripe", action="store_true",
                        help="landmark mode: label unripe apples '따지 않음' with no point or corridor (ripe-scene demo); "
                             "off by default so the team clip keeps the hollow points on its unripe apples")
    parser.add_argument("--order", choices=("none", "ripe"), default=None,
                        help="ripe: number 익음 apples in picking order (unripe apples are never picked). Adds _순서")
    parser.add_argument("--style", choices=("dot", "box", "clear"), default="dot",
                        help="dot (default): corridor boxes and labels with a ringed dot on the apple at the bottom "
                             "point (cyan candidate, amber blocked), drawn above the labels. box: the earlier small "
                             "triangle; adds _상자표시. clear: big markers with arrows, no corridor boxes, short "
                             "labels; adds _새표시")
    args = parser.parse_args()
    args.calyx = args.approach == "bottom" and not args.bottom_only and not args.screen_bottom
    args.side = args.approach == "side"
    args.both = args.approach == "both"
    if args.side and args.detach == "support_twist_pull":
        args.detach = "side_twist_pull"
    if args.both:
        args.detach = "support_twist_pull"  # calyx cup; the side cup uses side_twist_pull (a_side below)
    if args.order is None:
        args.order = "ripe" if (args.calyx and args.style=="dot") or args.side or args.both else "none"
    if args.side or args.both:
        args.style = "side"
    elif args.approach != "bottom" or args.screen_bottom:
        args.style = "box"  # front approach and the RGB experiment keep their own drawing and names
    elif args.style == "box":
        args.tag += "_상자표시"
    elif args.style == "clear":
        args.tag += "_새표시"
    if args.order != "none":
        if not (args.side or args.both) and (args.approach != "bottom" or args.style != "dot"):
            parser.error("--order needs the side or both approach, or the bottom approach with --style dot")
        args.tag += "_순서"
    calyx_threshold = None
    if args.side:
        args.tag += "_옆면"
    if args.both:
        args.tag += "_악와옆면"
    if args.calyx or args.side or args.both:
        args.tag += "_그림자판정" if args.calyx else ""
        missing = [n for n in args.scenes if not (args.calyx_results / f"{n}.jsonl").is_file()]
        if missing:
            parser.error(f"Generate automatic landmark tracks for {missing} using predict_calyx_video.py")
    elif args.bottom_only:
        args.tag += "_아래끝"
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
    states = (BOTTOM_STATES if args.approach == "bottom" else BOTH_STATES if args.both
              else SIDE_STATES if args.side else STATES)
    if args.calyx:
        states += (CALYX,HOLD)
    if args.screen_bottom:
        states += ("아래 막힘(영상 장애물)", "아래 보류(통로 재확인)")
    a = Assumptions(cup_mm=args.cup_mm, supply_kpa=args.supply_kpa, friction=args.friction, detach=args.detach)
    a_side = Assumptions(cup_mm=args.cup_mm, supply_kpa=args.supply_kpa, friction=args.friction,
                         detach="side_twist_pull") if args.both else None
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
    numbered = {}
    with ExitStack() as stack:
        decisions = (stack.enter_context((OUT/f"흡착점_프레임판정{args.tag}.jsonl").open("w",encoding="utf8"))
                     if args.calyx or args.side or args.both else None)
        streams = {}
        detach = detach_text([required(float(r["weight_g"]), a) for (src, _), rs in values.items()
                              if src in args.scenes for r in rs])
        for lay in outputs:
            footer = (footer_lines_clear(lay, a, detach) if args.style == "clear"
                      else footer_lines_both(lay, a) if args.both
                      else footer_lines(lay, a, args.approach, args.screen_bottom))
            if args.calyx:
                footer=footer_lines(lay,a,args.approach,args.screen_bottom)
                footer=[CALYX_LEGEND if line.startswith("▲ = ") else line for line in footer]
            elif args.style == "dot":
                footer = [(CALYX_LEGEND if args.calyx else DOT_LEGEND) if line.startswith("▲ = ") else line
                          for line in footer]
            if args.both and args.order != "none":
                footer=["번호 = 익음 · 컵 자리(악와부 또는 옆면)가 있는 사과의 추정 접근 순서 (화면 크기 / 추정 지름 기준)"
                        + ("   |   미숙은 따지 않음" if args.skip_unripe else "")] + footer
            elif args.side and args.order != "none":
                footer=["번호 = 익음 · 옆면 후보인 사과의 추정 접근 순서 (화면 크기 / 추정 지름 기준)"
                        + ("   |   미숙은 따지 않음" if args.skip_unripe else "")] + footer
            elif args.calyx and args.order != "none":
                footer=["번호 = 익음 · 악와부 확인 · 아래 통로 후보인 사과의 추정 접근 순서 (화면 크기 / 추정 지름 기준)"
                        + ("   |   미숙은 따지 않음" if args.skip_unripe else "")] + footer
            elif args.order != "none":
                who = "익음 사과만 땀"
                footer = [f"번호 = 따는 순서: 지금 딸 수 있는 사과 중 가까운 것부터(화면 크기 ÷ 추정 지름, 깊이 없음), "
                          f"막힌 사과는 막는 사과를 딴 뒤   |   {who}",
                          "아래 통로가 일부 화면 밖이면 보이는 부분만 확인   |   번호 없는 사과: 미숙은 '따지 않음', "
                          "익은 사과는 막힘·보류 상태"] + footer
            streams[lay] = (stack.enter_context(encoder(names[lay], WIDTH, HEIGHT + 12 + 22 * len(footer))), footer)
        for name in args.scenes:
            frames = prepare(merged_records(name, "v4s"))
            v4s = rows_by_frame(WORK / "preds" / "v4s" / f"{name}.jsonl") if args.approach=="front" else {}
            suction = suction_by_frame(name) if args.approach == "front" else None
            meta = load(WORK / "segments" / f"{name}.json")
            n, fps = meta["frames"], meta["fps"]
            if suction is not None and len(suction) != n:
                raise ValueError(f"{name}: suction results cover {len(suction)} of {n} frames")
            repeats = np.bincount(np.minimum(n - 1, np.floor(np.arange(round(n * 30 / fps)) * fps / 30 + 1e-7).astype(int)), minlength=n)
            clip = str(meta.get("clip", ""))
            credit = ("팀원 촬영 영상" if name.startswith("friend") else
                      f"Pexels {clip.split('_')[1]}" if clip.startswith("pexels_") else f"Pixabay {name.split('_')[0]}")
            previous = {lay: {} for lay in outputs}
            scale_hist = defaultdict(list)
            fusion = ScenePoints(args.calyx_results/f"{name}.jsonl",args.point_tracks/f"{name}.jsonl",n,
                                SUCTION/"shadow_gate.json",(WIDTH,HEIGHT),fps) if args.calyx or args.side or args.both else None
            side_scale = defaultdict(list)
            side_xy = defaultdict(lambda: deque(maxlen=5))
            if fusion:
                calyx_threshold=fusion.base_threshold
            numbered[name] = set()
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
                    points=fusion.match(bgr,k,[int(r["id"]) for r in rows_k],regions) if fusion else None
                    xs=[p["xy"][0] if p["xy"] else None for p in points] if points is not None else None
                    planned = plan_all_rgb(regions, bgr.shape[:2], [float(r["diameter_mm"]) for r in rows_k], s=BOTTOM,
                                           contact_xs=xs if args.calyx else None)
                    if lane_model is not None:
                        apply_view_check(bgr, planned, lane_model)
                items = []
                for i, (row, cs) in enumerate(zip(rows_k, outlines)):
                    force = required(float(row["weight_g"]), a)
                    lane = None
                    if args.side:
                        res = planned[i]
                        if res is not None and res.get("px_per_mm"):
                            side_scale[row["id"]].append(float(res["px_per_mm"]))
                        scale = float(np.median(side_scale[row["id"]])) if side_scale[row["id"]] else None
                        landmark = points[i]["xy"] if points is not None else None
                        state, xy, r_cup = side_point(regions[i], res, scale, args.cup_mm, landmark)
                        if xy is not None:
                            side_xy[row["id"]].append(xy)
                            xy = tuple(float(v) for v in np.median(np.array(side_xy[row["id"]]), axis=0))
                        row = dict(row, cup_r_px=r_cup)
                    elif args.both:
                        res = planned[i]
                        if res is not None and res.get("px_per_mm"):
                            side_scale[row["id"]].append(float(res["px_per_mm"]))
                        scale = float(np.median(side_scale[row["id"]])) if side_scale[row["id"]] else None
                        landmark = points[i]["xy"] if points is not None else None
                        state, xy, r_cup, mode = both_point(regions[i], res, scale, args.cup_mm, landmark)
                        if mode == "옆면" and xy is not None:  # the side point is smoothed like --approach side
                            side_xy[row["id"]].append(xy)
                            xy = tuple(float(v) for v in np.median(np.array(side_xy[row["id"]]), axis=0))
                        elif mode == "악와":  # the landmark is already checked for consistency frame to frame
                            side_xy[row["id"]].clear()
                        force = required(float(row["weight_g"]), a if mode == "악와" else a_side)
                        row = dict(row, cup_r_px=r_cup, cup_mode=mode)
                    elif args.approach == "front":
                        s = suction[k].get(link[i]) if i in link else None
                        state = state_of(s)
                        xy = s["xy_px"] if s is not None and state == "후보" else None
                    else:
                        result = planned[i]
                        state = bottom_state(result)
                        shown = ("아래 후보", "아래 막힘(사과)") if args.style != "box" else ("아래 후보",)
                        xy = result["xy_px"] if state in shown else None
                        if result is not None and result.get("corridor") and state != "아래 보류(화면 밖)":
                            lane = result["corridor"]["box_px"]
                    if args.calyx:
                        xy=points[i]["xy"]
                        if xy is None:
                            state,lane=HOLD,None
                        elif state=="아래 후보":
                            state=CALYX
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
                badges = []
                if args.calyx or args.side or args.both:
                    pickable = (CALYX_CUP, SIDE_OK) if args.both else (SIDE_OK,) if args.side else (CALYX,)
                    ready=[]
                    for i,(row,cs,state,xy,force,lane) in enumerate(items):
                        if row["ripeness"]=="익음" and state in pickable:
                            history=scale_hist[row["id"]]
                            if (planned[i] or {}).get("px_per_mm"):  # a calyx cup can outlive this frame's fit
                                history.append(planned[i]["px_per_mm"])
                            if history:
                                ready.append((i,float(np.median(history)),int(row["id"])))
                    order={i:j for j,(i,_,_) in enumerate(sorted(ready,key=lambda r:(-r[1],r[2])),1)} if args.order=="ripe" else {}
                    for i,(row,cs,state,xy,force,lane) in enumerate(items):
                        if i in order:
                            row=dict(row,order=order[i])
                            items[i]=(row,cs,state,xy,force,lane)
                            numbered[name].add(row["id"])
                        decision=dict(scene=name,frame=k,id=int(row["id"]),ripeness=row["ripeness"],
                                      diameter_mm=float(row["diameter_mm"]),weight_g=float(row["weight_g"]),
                                      holding_n=force["transfer_phase_n"] if force else None,state=state,
                                      corridor_status=None if args.both else (planned[i] or {}).get("status"),
                                      cup_mode=row.get("cup_mode"),order=order.get(i),**points[i])
                        decisions.write(json.dumps(decision,ensure_ascii=False)+"\n")
                    if args.skip_unripe:  # labelled but never picked: no point, no corridor (same as the dot mode)
                      items=[(dict(row,skip=f"따지 않음 ({row['ripeness']})"),cs,"판정 없음",None,force,None)
                             if row["ripeness"]!="익음" else (row,cs,state,xy,force,lane)
                             for row,cs,state,xy,force,lane in items]
                elif args.order != "none":
                    for i, item in enumerate(items):
                        sc = (planned[i] or {}).get("px_per_mm")
                        if sc:
                            scale_hist[item[0]["id"]].append(float(sc))
                    numbers, after, note, kinds = picking_sequence(items, planned, regions, scale_hist, args.order)
                    shown = []
                    for i, (row, cs, state, xy, force, lane) in enumerate(items):
                        if i not in numbers:
                            if row["ripeness"] != "익음":  # labelled, never picked: no point, no corridor
                                shown.append((dict(row, skip=f"따지 않음 ({row['ripeness']})"), cs, "판정 없음",
                                              None, force, None))
                            else:  # ripe but not pickable in this frame: its own suction state
                                shown.append((row, cs, state, xy, force, lane))
                            continue
                        row = dict(row, order=numbers[i])
                        if i in after:
                            row["after"] = after[i]
                        if i in note:
                            row["note"] = note[i]
                        if state == CALYX:
                            shown.append((row, cs, state, xy, force, None))
                        else:
                            res = planned[i]
                            state = "아래 후보" if kinds[i] == "free" else "아래 막힘(사과)"
                            shown.append((row, cs, state, res["xy_px"], force, res["corridor"]["box_px"]))
                        numbered[name].add(row["id"])
                        pts = np.concatenate(cs).reshape(-1, 2)
                        x, y, w, h = cv2.boundingRect(pts)
                        badges.append((x + w / 2, y + min(16, h / 3), numbers[i]))
                    items = shown
                for lay in outputs:
                    stream, footer = streams[lay]
                    canvas, previous[lay] = draw(rgb.copy(), items, previous[lay], lay, footer, credit, "landmark" if args.calyx else args.style)
                    if badges:
                        d = ImageDraw.Draw(canvas)
                        for bx, by, num in badges:
                            d.ellipse((bx - 14, by - 14, bx + 14, by + 14), fill=WHITE, outline=INK, width=3)
                            d.text((bx, by + 1), str(num), font=BADGE, fill=INK, anchor="mm")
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
        style=args.style,
        order=args.order,
        calyx_threshold=calyx_threshold,
        numbered_apples={name: len(v) for name, v in numbered.items()},
        bottom_settings=None if args.approach == "front" else {k: v for k, v in vars(BOTTOM).items()},
        assumptions=describe(a),
        assumptions_side_cup=describe(a_side) if args.both else None,
        corridor_checked=not args.both,
        videos=[names[lay] for lay in outputs],
        observations={name: dict(total=sum(c.values()), **c) for name, c in counts.items()},
        apples={name: dict(count=sum(r["source"] == name for r in rows),
                           within_supply=sum(r["source"] == name and r["within_supply"] for r in rows),
                           ever_candidate=sum(r["source"] == name and (
                               r[f"frames_{CALYX_CUP}"] + r[f"frames_{SIDE_OK}"] if args.both
                               else r[f"frames_{CALYX if args.calyx else states[0]}"]) > 0 for r in rows),
                           ever_calyx_cup=sum(r["source"] == name and r[f"frames_{CALYX_CUP}"] > 0
                                              for r in rows) if args.both else None,
                           required_force_n=[round(min(r["required_force_n"] for r in rows if r["source"] == name), 1),
                                             round(max(r["required_force_n"] for r in rows if r["source"] == name), 1)],
                           hold_force_n=[round(min(r["transfer_phase_n"] for r in rows if r["source"] == name), 1),
                                         round(max(r["transfer_phase_n"] for r in rows if r["source"] == name), 1)])
                for name in args.scenes})
    (OUT / f"통합라벨_요약{args.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
