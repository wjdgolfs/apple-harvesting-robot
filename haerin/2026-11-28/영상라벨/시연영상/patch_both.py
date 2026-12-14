"""Make the --approach both versions of the two demo build scripts (12/14)."""
import re
from pathlib import Path

HERE = Path(__file__).parent
SIX = '''    import both_parts as BP
    segj = lambda s: json.load(open(D + rf"\\검출재학습\\segments\\{s}.json", encoding="utf-8"))
    src = lambda s: (lambda c: f"Pexels {c.split('_')[1]}" if c.startswith("pexels_") else f"Pixabay {s.split('_')[0]}")(segj(s)["clip"])
    NR = BP.numbers(__CSV_R__, __SUM_R__)
    NT = BP.numbers(D + r"\\과수원_후처리\\사과별_흡입력_영상_순서_악와옆면.csv", D + r"\\과수원_후처리\\통합라벨_요약_순서_악와옆면.json")
    print("numbers", NR, NT)
    ORDER3 = ["292292_d1", "40773896_d1", "31182856_d2", "14071435_d1", "35123994_d1", "40773896_d2", "5485677_d1",
              "39536036_d1", "47166_d1", "28122_d1", "91515_d1", "31182856_d3"]
    pk = BP.pink_example(D + r"\\과수원_후처리_익음영상\\흡착점_프레임판정_순서_악와옆면.jsonl", ORDER3, lambda s: segj(s)["fps"])
    print("pink example", pk)
    six_a = canvas(z, "⑥ 흡착 위치 (1) 옆면 · 하늘색 원", (
        "악와부가 안 보이면 옆면 중심 쪽에 40 mm 흡착컵 자리를 잡습니다. (원은 화면에 실제 크기로 그림)",
        "규칙: 원 전체가 세그멘테이션 마스크 안(가리지 않은 면) · 사과 중심 쪽(곡면 기울기 35° 이내)",
        "동작: 옆면 흡착 → 팔 축으로 회전 → 수평으로 당기기 (Tevel 특허 도 5–6)",
        f"필요 흡착력은 사과마다 {NR['f_side']}, 40 mm 흡착컵 이론 한계 82 N(-65 kPa) 안입니다."))
    if pk:
        j, xy, sc = pk
        zb = crop_zoom(__THREE__[j][:IMG_H], BP.crop_around(xy))
        six_b = canvas(zb, "⑥ 흡착 위치 (2) 악와부 · 분홍 원", (
            "악와부가 보이면 그 중심에 40 mm 흡착컵을 댑니다. 컵 테두리가 악와부 둘레의 껍질에 닿습니다.",
            "악와부 확인: 악와부 검출 모델 + 그림자 판별(9프레임 중앙값) + 연속 프레임 위치 일치",
            "동작: 아래에서 받치고 → 꼭지 축으로 회전 → 당기기 (Tevel 특허 도 7)",
            f"필요 흡착력은 사과마다 {NR['f_cal']}, 이론 한계 82 N 안입니다. 앞·아래 공간(통로)은 판정하지 않습니다."), credit=src(sc))
    else:
        six_b = six_a
    __SEGS__.append([six_a] * 120 + [six_b] * 120)
'''
SUMMARY = '''    __STILL__(summary_card(raw, "정리", [
        (f"익은 사과 근접 영상 {NR['scenes']}장면: 익은 사과 {NR['ripe']}개 중 {NR['numbered']}개에 흡착 위치와 번호",
         f"악와부 컵 {NR['cal']}개 · 옆면 컵 {NR['side']}개" + (f" · 보류 {NR['holds']}개 ({NR['hold_txt']})" if NR['holds'] else "")),
        (f"과수원 시험 영상 5편: 익은 사과 {NT['ripe']}개 중 {NT['numbered']}개 번호, 미숙 사과는 따지 않음", None),
        (f"필요 흡착력: 악와부 컵 {NR['f_cal']}, 옆면 컵 {NR['f_side']} < 40 mm 흡착컵 이론 한계 82 N",
         "악와부: 받치기 → 회전 → 당김 · 옆면: 흡착 → 회전 → 수평 당김 · 젖은 표면(마찰 0.3)에서도 한계 안"),
        ("한계", "흡착 위치는 영상으로 확인한 수준 · 깊이 정보 없이 RGB만 사용 · 앞·아래 공간(통로)은 판정하지 않음"),
    ], "공개 영상 출처: Pixabay, Pexels  |  흡착컵 크기와 진공도는 팀 가정"), __N__)
'''


def common(s):
    s = s.replace("_순서_옆면.", "_순서_악와옆면.")
    s = s.replace("흡착 위치(하늘색 원)", "흡착 위치(분홍·하늘색 원)")
    s = s.replace("익은 사과에 40 mm 흡착컵 자리(하늘색 원)와 따는 순서 번호가 붙습니다.",
                  "익은 사과에 40 mm 흡착컵 자리(악와부 분홍 원 · 옆면 하늘색 원)와 따는 순서 번호가 붙습니다.")
    s = s.replace("익은 사과에 40 mm 흡착컵 자리와 따는 순서 번호가 붙습니다.",
                  "익은 사과에 40 mm 흡착컵 자리(악와부 분홍 원 · 옆면 하늘색 원)와 따는 순서 번호가 붙습니다.")
    return s


def sub_once(pattern, repl, s):
    out, n = re.subn(pattern, lambda m: repl, s, count=1, flags=re.S)
    assert n == 1, pattern
    return out


# combined 2-minute version (title, steps, test, ripe 3 s scenes, summary)
s = common((HERE / "build_demo2m.py").read_text(encoding="utf-8"))
six = SIX.replace("__CSV_R__", r'D + r"\\과수원_후처리_익음영상\\사과별_흡입력_영상_순서_악와옆면.csv"').replace(
    "__SUM_R__", r'D + r"\\과수원_후처리_익음영상\\통합라벨_요약_순서_악와옆면.json"').replace("__THREE__", "ripe").replace("__SEGS__", "segs")
s = sub_once(r'    still\(canvas\(z, "⑥ 흡착 위치 고르기".*?\)\), 240\)\n', six, s)
s = sub_once(r'    still\(summary_card\(raw, "정리", \[.*?\), TOTAL - used\)\n', SUMMARY.replace("__STILL__", "still").replace("__N__", "TOTAL - used"), s)
(HERE / "build_demo2m_both.py").write_text(s, encoding="utf-8")

# demo-only + explanation version
s = common((HERE / "build_demo_split.py").read_text(encoding="utf-8"))
s = s.replace("_시연2분_순서_옆면.", "_시연2분_순서_악와옆면.")
s = s.replace("    num = numbers()\n", "    import both_parts as BP\n    num = dict(ripe=BP.numbers(CSV_NEW, SUM_NEW), test=BP.numbers(CSV_TEST, SUM_TEST))\n")
s = sub_once(r'    lo = min\(num.*?frange = f"\{lo:\.0f\}~\{hi:\.0f\} N"\n', "", s)
six = SIX.replace("__CSV_R__", "CSV_NEW").replace("__SUM_R__", "SUM_NEW").replace("__THREE__", "old").replace("__SEGS__", "ex")
s = sub_once(r'    still\(canvas\(z, "⑥ 흡착 위치 고르기".*?\)\), 240\)\n', six, s)
s = sub_once(r'    r, t = num\["ripe"\], num\["test"\]\n    hd = r\["holds"\]\n.*?\), 270\)\n', SUMMARY.replace("__STILL__", "still").replace("__N__", "270"), s)
(HERE / "build_demo_split_both.py").write_text(s, encoding="utf-8")
import ast
for f in ("build_demo2m_both.py", "build_demo_split_both.py"):
    ast.parse((HERE / f).read_text(encoding="utf-8"))
    print(f, "ok", (HERE / f).read_text(encoding="utf-8").count("_옆면."))
