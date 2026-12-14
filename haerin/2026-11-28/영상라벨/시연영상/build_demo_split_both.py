"""Demo video (label videos only, about 2 min) and a separate explanation video (12/10).

python build_demo_split.py DEMO.mp4 EXPLAIN.mp4   (Graduation venv: cv2, PIL, numpy; ffmpeg on PATH)
Uses only existing results: raw frames, cached detections and SAM 2 masks of 292292_d1, the two _순서_옆면 videos.
"""
import json
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

D = r"D:\Apple-harvest-data\13주차_실험"
RIPE_VID = D + r"\과수원_후처리_익음영상\사과옆_익음도_지름_무게_흡착_영상_순서_악와옆면.mp4"
TEST_VID = D + r"\과수원_후처리\사과옆_익음도_지름_무게_흡착_영상_순서_악와옆면.mp4"
SCENE, F = "292292_d1", 45
W, H, IMG_H, FPS, TOTAL = 1280, 864, 720, 30, 3600
BG = (24, 35, 31)
WHITE, GREY, CYAN, AMBER = (238, 238, 238), (185, 192, 190), (70, 225, 215), (255, 196, 70)
FONT, BOLD = r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\malgunbd.ttf"
XFADE = 8
font = lambda size, bold=False: ImageFont.truetype(BOLD if bold else FONT, size)


def read_rgb(path):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def video_frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def canvas(img720, title=None, lines=(), credit="Pixabay 292292"):
    """Image on top, dark footer with up to 4 explanation lines, step title banner on the image."""
    im = Image.new("RGB", (W, H), BG)
    im.paste(Image.fromarray(img720), (0, 0))
    d = ImageDraw.Draw(im, "RGBA")
    if title:
        f = font(30, True)
        x0, y0, x1, y1 = d.textbbox((0, 0), title, font=f)
        d.rounded_rectangle((16, 16, 16 + x1 - x0 + 36, 16 + y1 - y0 + 26), 10, fill=(20, 28, 25, 225), outline=CYAN + (255,), width=2)
        d.text((34, 16 + 13 - y0), title, font=f, fill=WHITE)
    f = font(21)
    y = IMG_H + 10
    for line in lines:
        d.text((18, y), line, font=f, fill=WHITE)
        y += 27
    if credit:
        fc = font(17)
        tw = d.textlength(credit, font=fc)
        d.text((W - 16 - tw, IMG_H + 12), credit, font=fc, fill=GREY)
    return np.asarray(im)


def card(bg720, big, subs=(), foot=None, big_size=50):
    """Full-frame card over a blurred, darkened frame."""
    base = Image.fromarray(bg720).resize((W, H)).filter(ImageFilter.GaussianBlur(14))
    base = Image.blend(base, Image.new("RGB", (W, H), BG), 0.72)
    d = ImageDraw.Draw(base)
    fb = font(big_size, True)
    blocks = [(big, fb, WHITE)] + [(s, font(26), WHITE if i == 0 else GREY) for i, s in enumerate(subs)]
    heights = [d.textbbox((0, 0), t, font=f)[3] - d.textbbox((0, 0), t, font=f)[1] for t, f, _ in blocks]
    gaps = [34] + [16] * (len(blocks) - 1)
    total = sum(heights) + sum(gaps[1:])
    y = (H - total) // 2 - 20
    for (t, f, c), h, g in zip(blocks, heights, gaps):
        tw = d.textlength(t, font=f)
        top = d.textbbox((0, 0), t, font=f)[1]
        d.text(((W - tw) / 2, y - top), t, font=f, fill=c)
        y += h + (g if t is big else 16)
        if t is big:
            d.line(((W - 120) / 2, y - 14, (W + 120) / 2, y - 14), fill=CYAN, width=3)
            y += 12
    if foot:
        ff = font(20)
        tw = d.textlength(foot, font=ff)
        d.text(((W - tw) / 2, H - 52), foot, font=ff, fill=GREY)
    return np.asarray(base)


def summary_card(bg720, title, items, foot):
    base = Image.fromarray(bg720).resize((W, H)).filter(ImageFilter.GaussianBlur(14))
    base = Image.blend(base, Image.new("RGB", (W, H), BG), 0.78)
    d = ImageDraw.Draw(base)
    ft, fi, fs = font(44, True), font(27, True), font(23)
    d.text((110, 90), title, font=ft, fill=WHITE)
    d.line((110, 160, 230, 160), fill=CYAN, width=3)
    y = 200
    for head, sub in items:
        d.ellipse((112, y + 12, 124, y + 24), fill=CYAN)
        d.text((140, y), head, font=fi, fill=WHITE)
        y += 42
        if sub:
            d.text((140, y), sub, font=fs, fill=GREY)
            y += 38
        y += 16
    d.text((110, H - 70), foot, font=font(20), fill=GREY)
    return np.asarray(base)


def detections(raw):
    sel = json.load(open(D + rf"\과수원_후처리_익음영상\cache\selected_{SCENE}.json", encoding="utf-8"))[str(F)]
    im = Image.fromarray(raw)
    d = ImageDraw.Draw(im, "RGBA")
    for it in sel:
        d.rectangle(tuple(it["box"]), outline=AMBER + (255,), width=4)
    for it in sel:
        x0, y0, x1, y1 = it["box"]
        d.rectangle((x0, y0 - 24, x0 + 62, y0), fill=AMBER + (235,))
        d.text((x0 + 6, y0 - 23), "사과", font=font(17, True), fill=(30, 30, 30))
    return np.asarray(im), len(sel)


def masks(raw):
    sam = json.load(open(D + rf"\과수원_후처리_익음영상\cache\sam_outlines_{SCENE}.json", encoding="utf-8"))
    keys = [k for k in sam if k.split("/")[1] == str(F)]
    pal = [(70, 225, 215), (130, 150, 255), (240, 110, 170), (180, 120, 240), (90, 200, 250), (255, 120, 220), (60, 170, 230), (160, 110, 255)]
    over = raw.copy()
    lines = raw.copy()
    for i, k in enumerate(sorted(keys)):
        polys = [np.asarray(c, np.int32).reshape(-1, 1, 2) for c in sam[k] if len(c) >= 3]
        col = pal[i % len(pal)]
        cv2.fillPoly(over, polys, col)
        cv2.polylines(lines, polys, True, col, 3, cv2.LINE_AA)
    out = cv2.addWeighted(over, 0.42, raw, 0.58, 0)
    edge = np.any(lines != raw, axis=2)
    out[edge] = lines[edge]
    return out, len(keys)


def spotlight(img720, rects=(), ellipses=()):
    m = np.zeros(img720.shape[:2], np.uint8)
    for x0, y0, x1, y1 in rects:
        cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 255, -1)
    for cx, cy, rx, ry in ellipses:
        cv2.ellipse(m, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, 255, -1)
    m = cv2.GaussianBlur(m, (31, 31), 0).astype(np.float32)[..., None] / 255
    return (img720 * (0.4 + 0.6 * m)).astype(np.uint8)


def crop_zoom(img720, rect):
    x0, y0, x1, y1 = [int(round(v)) for v in rect]
    return cv2.resize(img720[y0:y1, x0:x1], (W, IMG_H), interpolation=cv2.INTER_CUBIC)



RIPE_NEW = D + r"\과수원_후처리_익음영상\사과옆_익음도_지름_무게_흡착_영상_시연2분_순서_악와옆면.mp4"
CSV_NEW = D + r"\과수원_후처리_익음영상\사과별_흡입력_영상_시연2분_순서_악와옆면.csv"
SUM_NEW = D + r"\과수원_후처리_익음영상\통합라벨_요약_시연2분_순서_악와옆면.json"
CSV_TEST = D + r"\과수원_후처리\사과별_흡입력_영상_순서_악와옆면.csv"
SUM_TEST = D + r"\과수원_후처리\통합라벨_요약_순서_악와옆면.json"


def numbers():
    import csv
    out = {}
    for key, c, sm in (("ripe", CSV_NEW, SUM_NEW), ("test", CSV_TEST, SUM_TEST)):
        rows = list(csv.DictReader(open(c, encoding="utf-8-sig")))
        ripe = [r for r in rows if r["ripeness"] == "익음"]
        numbered = json.load(open(sm, encoding="utf-8"))["numbered_apples"]
        holds = {}
        for r in ripe:
            if int(r["frames_옆면 후보"]) == 0:
                st = max((k for k in r if k.startswith("frames_보류")), key=lambda k: int(r[k]))
                holds[st[7:]] = holds.get(st[7:], 0) + 1
        out[key] = dict(ripe=len(ripe), numbered=sum(numbered.values()), holds=holds,
                        force=[float(r["required_force_n"]) for r in ripe], scenes=len(numbered))
    return out


def write(frames_segs, out_path, fade_out=15):
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path], stdin=subprocess.PIPE)
    prev, n = None, 0
    for si, seg in enumerate(frames_segs):
        for i, fr in enumerate(seg):
            if prev is not None and i < XFADE:
                a = (i + 1) / (XFADE + 1)
                fr = (prev.astype(np.float32) * (1 - a) + fr.astype(np.float32) * a).astype(np.uint8)
            if si == len(frames_segs) - 1 and len(seg) - i <= fade_out:
                fr = (fr.astype(np.float32) * ((len(seg) - i - 1) / fade_out)).astype(np.uint8)
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
            n += 1
        prev = seg[-1]
    proc.stdin.close()
    proc.wait()
    print(out_path, "frames", n, "seconds", round(n / FPS, 1), "exit", proc.returncode)
    return n


def snap(path, idx, tag):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    if ok:
        cv2.imencode(".jpg", f)[1].tofile(path.rsplit("\\", 1)[0] + rf"\chkboth2\chk_{tag}.jpg")


def main(out_demo, out_explain):
    raw = read_rgb(D + rf"\검출재학습\frames\{SCENE}\{F:04d}.png")
    old = video_frames(RIPE_VID)
    ripe = video_frames(RIPE_NEW)
    test = video_frames(TEST_VID)
    import both_parts as BP
    num = dict(ripe=BP.numbers(CSV_NEW, SUM_NEW), test=BP.numbers(CSV_TEST, SUM_TEST))
    print(json.dumps(num, ensure_ascii=False)[:600], len(ripe), len(test))
    final = old[F][:IMG_H]
    det, n_det = detections(raw)
    msk, n_msk = masks(raw)

    # ---- demo: label videos only, short cards
    demo = []
    hold = lambda img, n: demo.append([img] * n)
    hold(card(raw, "사과 수확 로봇 비전 시연", ("영상 속 사과마다 익음도 · 지름 · 무게 · 흡착 위치 · 따는 순서를 표시",
                                            "카메라 영상(RGB)만 사용"), foot="3조"), 105)
    r, t = num["ripe"], num["test"]
    hold(card(ripe[0][:IMG_H], f"익은 사과 근접 영상 {r['scenes']}장면", ("공개 영상(Pixabay·Pexels)에서 검출기 학습에 쓰지 않은 구간",
                                                                    "익은 사과에 40 mm 흡착컵 자리(악와부 분홍 원 · 옆면 하늘색 원)와 따는 순서 번호가 붙습니다.")), 75)
    demo.append(ripe)
    hold(card(test[0][:IMG_H], "과수원 시험 영상 5편", ("공개 영상(Pixabay) 4구간 + 팀원 촬영 영상 1편",
                                                     f"대부분 미숙 사과라 '따지 않음'으로 표시되고, 익은 사과 {t['ripe']}개에만 번호가 붙습니다.")), 75)
    demo.append(test)
    n_demo = write(demo, out_demo)
    for tag, idx in (("d_title", 50), ("d_ripe_card", 150), ("d_ripe_mid", 180 + len(ripe) // 2), ("d_test_card", 180 + len(ripe) + 40)):
        snap(out_demo, idx, tag)

    # ---- explanation: processing steps on one frame + summary
    ex = []
    still = lambda img, n: ex.append([img] * n)
    still(card(raw, "처리 과정", ("카메라 영상 한 장면이 라벨이 되기까지", "검출 → 세그멘테이션 마스크 → 결과 라벨 → 흡착 위치")), 105)
    still(canvas(raw, "① 카메라 영상", ("로봇 카메라가 보는 RGB 영상의 한 장면입니다.",
                                          "이 장면 하나로 처리 과정을 차례로 보여 드립니다.")), 150)
    still(canvas(det, "② 사과 검출 · 바운딩 박스", (f"사과 사진으로 다시 학습한 YOLOv8 small 검출기(v4)가 사과 {n_det}개를 찾았습니다.",
                                                  "프레임 사이 추적으로 같은 사과를 이어 보고, 0.5초 이상 이어서 잡힌 사과만 남깁니다.")), 150)
    still(canvas(msk, "③ 세그멘테이션 마스크", ("SAM 2가 바운딩 박스 안에서 사과 픽셀만 골라냅니다.",
                                               "잎·가지·다른 사과에 가린 부분은 마스크에서 빠집니다. 지름 추정과 흡착 위치에 씁니다.")), 150)
    still(canvas(final, "④ 사과마다 결과 라벨", ("익음도 · 지름 · 예상 무게 · 흡착 위치(분홍·하늘색 원) · 따는 순서 번호를 붙입니다.",
                                              "익음도·지름·무게는 후지 사진으로 학습한 추정값이고, 지름은 깊이 정보 없이 영상만으로 추정합니다.",
                                              "미숙 사과는 '따지 않음'으로 표시하고 번호를 주지 않습니다.")), 180)
    # zoom on apple 1 (label left of it)
    target = (250, 300, 250 + 700, 300 + 700 * IMG_H / W)
    zoom_in = []
    for i in range(24):
        t = (1 - np.cos(np.pi * i / 23)) / 2
        rect = [a + (b - a) * t for a, b in zip((0, 0, W, IMG_H), target)]
        zoom_in.append(crop_zoom(final, rect))
    z = crop_zoom(final, target)
    lab = ("1번 = 따는 순서(가까운 사과부터) · 익음 = 익음도 판정 · 79 mm = 추정 지름 · 228 g = 예상 무게",
           "옆면 후보 = 40 mm 흡착컵을 댈 자리가 있음 · 유지 10 N = 붙잡고 옮길 때 필요한 흡착력",
           "뜯기 49 N(당김) = 꼭지에서 떼어낼 때 필요한 흡착력 (괄호 = 힘이 가장 많이 드는 단계)")
    k = W / 700
    zx = lambda x: (x - target[0]) * k
    zy = lambda y: (y - target[1]) * k
    label1 = (zx(266), zy(349), zx(634), zy(411))
    apple1 = (zx(779), zy(536), 151 * k + 14, 132 * k + 14)
    z5 = spotlight(z, rects=[label1], ellipses=[apple1])
    fade = [spotlight(z, rects=[label1], ellipses=[apple1]) * 0 + (z.astype(np.float32) * (1 - a) + z5.astype(np.float32) * a).astype(np.uint8)
            for a in np.linspace(0, 1, 12)]
    ex.append([canvas(f, "⑤ 라벨 읽는 법", lab) for f in zoom_in + fade] + [canvas(z5, "⑤ 라벨 읽는 법", lab)] * (240 - len(zoom_in) - len(fade)))
    z = spotlight(z, ellipses=[apple1])
    import both_parts as BP
    segj = lambda s: json.load(open(D + rf"\검출재학습\segments\{s}.json", encoding="utf-8"))
    src = lambda s: (lambda c: f"Pexels {c.split('_')[1]}" if c.startswith("pexels_") else f"Pixabay {s.split('_')[0]}")(segj(s)["clip"])
    NR = BP.numbers(CSV_NEW, SUM_NEW, D + r"\과수원_후처리_익음영상\흡착점_프레임판정_시연2분_순서_악와옆면.jsonl")
    NT = BP.numbers(D + r"\과수원_후처리\사과별_흡입력_영상_순서_악와옆면.csv", D + r"\과수원_후처리\통합라벨_요약_순서_악와옆면.json", D + r"\과수원_후처리\흡착점_프레임판정_순서_악와옆면.jsonl")
    print("numbers", NR, NT)
    ORDER3 = ["292292_d1", "40773896_d1", "31182856_d2", "14071435_d1", "35123994_d1", "40773896_d2", "5485677_d1",
              "39536036_d1", "47166_d1", "28122_d1", "91515_d1", "31182856_d3"]
    pk = BP.pink_example(D + r"\과수원_후처리_익음영상\흡착점_프레임판정_순서_악와옆면.jsonl", ORDER3, lambda s: segj(s)["fps"])
    print("pink example", pk)
    six_a = canvas(z, "⑥ 흡착 위치 (1) 옆면 · 하늘색 원", (
        "악와부가 안 보이면 옆면 중심 쪽에 40 mm 흡착컵 자리를 잡습니다. (원은 화면에 실제 크기로 그림)",
        "규칙: 원 전체가 세그멘테이션 마스크 안(가리지 않은 면) · 사과 중심 쪽(곡면 기울기 35° 이내)",
        "동작: 옆면 흡착 → 팔 축으로 회전 → 수평으로 당기기 (Tevel 특허 도 5–6)",
        f"필요 흡착력은 사과마다 {NR['f_side']}, 40 mm 흡착컵 이론 한계 82 N(-65 kPa) 안입니다."))
    if pk:
        j, xy, sc = pk
        zb = crop_zoom(old[j][:IMG_H], BP.crop_around(xy))
        six_b = canvas(zb, "⑥ 흡착 위치 (2) 악와부 · 분홍 원", (
            "악와부가 보이면 그 중심에 40 mm 흡착컵을 댑니다. 컵 테두리가 악와부 둘레의 껍질에 닿습니다.",
            "악와부 확인: 악와부 검출 모델 + 그림자 판별(9프레임 중앙값) + 연속 프레임 위치 일치",
            "동작: 아래에서 받치고 → 꼭지 축으로 회전 → 당기기 (Tevel 특허 도 7)",
            f"필요 흡착력은 사과마다 {NR['f_cal']}, 이론 한계 82 N 안입니다. 앞·아래 공간(통로)은 판정하지 않습니다."), credit=src(sc))
    else:
        six_b = six_a
    ex.append([six_a] * 120 + [six_b] * 120)
    still(summary_card(raw, "정리", [
        (f"익은 사과 근접 영상 {NR['scenes']}장면: 익은 사과 {NR['ripe']}개 중 {NR['numbered']}개에 흡착 위치와 번호",
         f"번호 받은 사과: 악와부 컵 {NR['cal']}개 · 옆면 컵 {NR['side']}개" + (f"  |  나머지 {NR['holds']}개 보류 ({NR['hold_txt']})" if NR['holds'] else "")),
        (f"과수원 시험 영상 5편: 익은 사과 {NT['ripe']}개 중 {NT['numbered']}개 번호, 미숙 사과는 따지 않음", None),
        (f"필요 흡착력: 악와부 컵 {NR['f_cal']}, 옆면 컵 {NR['f_side']} < 40 mm 흡착컵 이론 한계 82 N",
         "악와부: 받치기 → 회전 → 당김 · 옆면: 흡착 → 회전 → 수평 당김 · 젖은 표면(마찰 0.3)에서도 한계 안"),
        ("한계", "흡착 위치는 영상으로 확인한 수준 · 깊이 정보 없이 RGB만 사용 · 앞·아래 공간(통로)은 판정하지 않음"),
    ], "공개 영상 출처: Pixabay, Pexels  |  흡착컵 크기와 진공도는 팀 가정"), 270)
    write(ex, out_explain)
    for tag, idx in (("e_rules", 105 + 150 * 3 + 180 + 240 + 100), ("e_sum", sum(len(s) for s in ex) - 60)):
        snap(out_explain, idx, tag)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
