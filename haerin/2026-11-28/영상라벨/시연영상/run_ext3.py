"""Third driver (12/10): parallel select (4 at a time) and SAM 2 (2 processes); skips steps finished after T.
Second driver (12/10): wait for the first driver's clip preparation, stop it, then run
select -> SAM 2 -> values (thread A) in parallel with v4x tracks -> calyx landmarks (thread B), then the labels."""
import subprocess, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from windows import WINDOWS

YOLO = r"C:\apple-harvest-vision\.venv-yolo\Scripts\python.exe"
PY = r"C:\Users\sclov\PycharmProjects\Graduation-project\.venv\Scripts\python.exe"
W = Path(r"D:\Apple-harvest-data\13주차_실험")
CWD = W / "과수원_후처리_익음영상"
SUC = Path(r"D:\Apple-harvest-data\통합데모_개선본\흡착점")
V4X = r"C:\apple-harvest-vision\haerin\2026-11-28\weights\close_v4x.pt"
TRK = r"C:\apple-harvest-vision\haerin\2026-11-28\영상확인\track_ripeness.py"
NAMES = [w[0] for w in WINDOWS]
T0 = time.time()
LOCK = threading.Lock()


def log(msg):
    with LOCK:
        print(f"[{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def run(tag, *cmd):
    p = subprocess.run([str(c) for c in cmd], cwd=CWD, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    tail = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
    log(f"{tag} rc={p.returncode} {tail[0][:150]}")
    if p.returncode:
        log((p.stdout + p.stderr)[-2000:])
        raise RuntimeError(f"failed: {cmd[:4]}")


def busy(pattern):
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          f"(Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -match '{pattern}' }}).ProcessId"],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.split()
    return [int(x) for x in out if x.isdigit()]



from concurrent.futures import ThreadPoolExecutor
import datetime
T = datetime.datetime(2026, 12, 10, 20, 39, 50).timestamp()  # second driver took over here; older files are stale
done = lambda p: p.exists() and p.stat().st_mtime > T
errors = []


def thread_a():
    try:
        todo = [n for n in NAMES if not (done(CWD / "cache" / f"selected_{n}.json") and done(CWD / "cache" / f"selected_frames_{n}.pkl"))]
        log(f"A select todo {todo}")
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda n: run(f"A select {n}", PY, "-X", "utf8", "-B", "demo_clip.py", "--select", n), todo))
        import json
        size = {n: json.loads((W / "검출재학습/segments" / f"{n}.json").read_text(encoding="utf-8"))["frames"] for n in NAMES}
        halves, load = ([], []), [0, 0]
        for n in sorted(NAMES, key=lambda n: -size[n]):
            i = load.index(min(load)); halves[i].append(n); load[i] += size[n]
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda h: run(f"A SAM 2 {h}", YOLO, "-X", "utf8", "-B", "sam_outlines.py", *h, "--batch"), halves))
        for n in NAMES:  # values share one CSV (read-modify-write): one at a time
            run(f"A values {n}", PY, "-X", "utf8", "-B", "demo_clip.py", "--values", n)
    except Exception as e:
        errors.append(e)


def thread_b():
    try:
        for n in NAMES:
            if done(W / "검출재학습/preds/v4x" / f"{n}.meta.json"):
                continue
            run(f"B v4x {n}", YOLO, "-X", "utf8", "-B", TRK, W / "검출재학습/segments" / f"{n}_hq.mp4", V4X,
                W / "검출재학습/preds/v4x" / f"{n}.jsonl")
        for n in NAMES:
            if done(SUC / "영상결과/학습_흡착중심" / f"{n}.json"):
                continue
            run(f"B calyx {n}", YOLO, "-X", "utf8", "-B", SUC / "predict_calyx_video.py", "--video",
                W / "검출재학습/segments" / f"{n}_hq.mp4", "--tracks", W / "검출재학습/preds/v4x" / f"{n}.jsonl",
                "--out", SUC / "영상결과/학습_흡착중심" / f"{n}.mp4")
    except Exception as e:
        errors.append(e)


for pid in busy(r"Graduation-project.*run_ext2\.py"):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, stdin=subprocess.DEVNULL)
time.sleep(3)
log("second driver stopped")
ta, tb = threading.Thread(target=thread_a), threading.Thread(target=thread_b)
ta.start(); tb.start(); ta.join(); tb.join()
if errors:
    raise SystemExit(f"stopped: {errors}")
order = ["292292_d1", "40773896_e1", "31182856_e2", "14071435_e1", "35123994_e1", "40773896_e2", "5485677_e1",
         "39536036_e1", "47166_e1", "28122_e1", "91515_e1", "31182856_e3"]
run("labels", PY, "-X", "utf8", "-B", "통합라벨.py", "--approach", "side", "--skip-unripe", "--tag", "_시연2분", "--scenes", *order)
log("done")
