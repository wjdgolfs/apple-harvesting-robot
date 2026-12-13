"""Render visible calyx points for every tracked apple, using a calibrated TorchScript model."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
import torch

from calyx_data import apple_crop, crop_window
from calyx_model import image_tensor, read_peaks
from video_model import crop_mask, match_regions, rows_by_frame

HERE = Path(__file__).resolve().parent
PINK = (135, 46, 255)


def gate(row, peak, threshold, last):
    u, v, score = peak
    x, y, side = crop_window(row["box"])
    xy = (round(x + u * side), round(y + v * side))
    if score < threshold:
        return None, "low_score", None
    contours = [np.asarray(c, np.int32) for c in row["contours"] if len(c) >= 3]
    if not any(cv2.pointPolygonTest(c, xy, False) >= 0 for c in contours):
        return None, "outside_mask", None
    point = np.array([u, v])
    if last is None or np.linalg.norm(point - last) > .12:
        return None, "await_second_frame", point
    return xy, "visible", point


def load_sizes(path, outlines_path, scene):
    outlines = json.loads(outlines_path.read_text(encoding="utf-8"))
    by_frame = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source"] != scene:
                continue
            polys = outlines.get(f"{scene}/{row['frame']}/{row['id']}")
            if polys:
                value = dict(diameter_mm=float(row["diameter_mm"]), estimated_weight_g=float(row["weight_g"]),
                             size_method=row["method"], size_track=int(row["id"]))
                by_frame[int(row["frame"])].append((polys, value))
    if not by_frame:
        raise ValueError(f"No size tracks with outlines for {scene}")
    return by_frame


def join_sizes(rows, sizes, shape):
    predicted = [(i, crop_mask(r["contours"], shape)) for i, r in enumerate(rows)]
    measured = [(value, crop_mask(polys, shape)) for polys, value in sizes]
    predicted = [(i, mask) for i, mask in predicted if mask is not None]
    measured = [(value, mask) for value, mask in measured if mask is not None]
    pairs = match_regions([m for _, m in predicted], [m for _, m in measured])
    return {rows[predicted[i][0]]["track"]: measured[j][0] for i, j in pairs.items()}


def draw(frame, row, xy, size):
    contours = [np.asarray(c, np.int32) for c in row["contours"] if len(c) >= 3]
    cv2.polylines(frame, contours, True, (130, 132, 126) if xy is None else (119, 207, 159), 1, cv2.LINE_AA)
    if xy is not None:
        if size:
            label = f"~{size['diameter_mm']:.0f} mm / ~{size['estimated_weight_g']:.0f} g"
            x = max(1, min(frame.shape[1]-145, round(row["box"][0])))
            y = max(41, round(row["box"][1]) - 4)
            cv2.putText(frame, label, (x, y), 0, .45, (16, 23, 19), 3, cv2.LINE_AA)
            cv2.putText(frame, label, (x, y), 0, .45, (250, 245, 245), 1, cv2.LINE_AA)
        cv2.circle(frame, xy, 7, (25, 20, 25), 4, cv2.LINE_AA)
        cv2.circle(frame, xy, 7, PINK, 2, cv2.LINE_AA)
        cv2.circle(frame, xy, 1, (255, 255, 255), -1, cv2.LINE_AA)


def render(model, device, threshold, video, tracks, out, sizes=None):
    meta = json.loads(tracks.with_suffix(".meta.json").read_text(encoding="utf-8-sig"))
    by_frame = rows_by_frame(tracks)
    cap = cv2.VideoCapture(str(video))
    width, height, fps = meta["width"], meta["height"], meta["fps"]
    previous, track_ids, totals = {}, set(), Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not cap.isOpened():
            raise OSError(video)
        source_aspect = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > .02 or abs(source_aspect - width / height) > .01:
            raise ValueError(f"Track timing or aspect ratio differs from {video}")
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            mp4, coords = Path(tmp)/"overlay.mp4", Path(tmp)/"points.jsonl"
            cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size",
                   f"{width}x{height}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                   "-preset", "veryfast", "-threads", "3", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(mp4)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc, coords.open("w", encoding="utf-8") as log:
                try:
                    for k in range(meta["frames"]):
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError(f"Video ended before tracked frame {k}")
                        if frame.shape[:2] != (height, width):
                            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                        rows = by_frame.get(k, [])
                        matched = join_sizes(rows, sizes.get(k, []), frame.shape) if sizes else {}
                        current, issued = {}, 0
                        for start in range(0, len(rows), 48):
                            batch = rows[start:start+48]
                            crops = [apple_crop(frame, row["box"]) for row in batch]
                            # Draw only after every crop has been extracted from the clean frame.
                            peaks = read_peaks(model(image_tensor(crops, device)))
                            for r, peak in zip(batch, peaks):
                                tid = r["track"]
                                xy, status, pos = gate(r, peak, threshold, previous.get(tid))
                                if pos is not None:
                                    current[tid] = pos
                                if xy is not None:
                                    track_ids.add(tid)
                                    issued += 1
                                totals[status] += 1
                                r["xy"] = xy
                                record = dict(frame=k, track=tid, box=r["box"], xy_px=xy,
                                              score=round(float(peak[2]), 5), status=status)
                                if sizes:
                                    record["size"] = matched.get(tid)
                                log.write(json.dumps(record) + "\n")
                        for r in rows:
                            draw(frame, r, r["xy"], matched.get(r["track"]))
                        previous = current
                        cv2.rectangle(frame, (0, 0), (min(375, width-1), 26), (27, 27, 27), -1)
                        cv2.circle(frame, (13, 13), 6, PINK, 2, cv2.LINE_AA)
                        cv2.putText(frame, f"Visible calyx: {issued}  |  tracked: {len(rows)}", (28, 19),
                                    cv2.FONT_HERSHEY_SIMPLEX, .52, (250, 248, 250), 1, cv2.LINE_AA)
                        proc.stdin.write(frame.tobytes())
                    if cap.read()[0]:
                        raise ValueError("The video extends beyond the tracked interval")
                finally:
                    proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("FFmpeg could not encode the overlay")
            coords.replace(out.with_suffix(".jsonl"))
            mp4.replace(out)
    finally:
        cap.release()
    return dict(frames=meta["frames"], fps=fps, resolution=[width, height], threshold=threshold,
                tracks_with_point=len(track_ids), counts=dict(totals))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=HERE/"calyx_locator.pt")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True, help="tracker JSONL with sibling .meta.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=Path, help="existing per-frame size and mass CSV")
    p.add_argument("--size-outlines", type=Path, help="corresponding SAM contours in tracker coordinates")
    args = p.parse_args()
    if bool(args.sizes) != bool(args.size_outlines):
        p.error("Supply --sizes and --size-outlines together")
    sizes = load_sizes(args.sizes, args.size_outlines, args.tracks.stem) if args.sizes else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extra = {"threshold.json": ""}
    with args.model.open("rb") as stream:
        model = torch.jit.load(stream, map_location=device, _extra_files=extra).eval()
    with torch.inference_mode():
        result = render(model, device, json.loads(extra["threshold.json"]), args.video, args.tracks, args.out, sizes)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
