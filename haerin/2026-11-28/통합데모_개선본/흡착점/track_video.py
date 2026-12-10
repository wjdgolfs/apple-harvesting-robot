"""Overlay suction proposals on a video using the project's per-frame apple tracks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from threadpoolctl import threadpool_limits

from suction_force import required
from video_model import FEATURES, HERE, crop_mask, rescale_contours, rows_by_frame, samples
from view_gate import screen


def flow_positions(previous, current, active):
    if previous is None or not active:
        return {}
    ids = list(active)
    points = np.asarray([active[k] for k in ids], np.float32).reshape(-1,1,2)
    next_pts, good, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    back, good_back, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_pts, None)
    consistent = (good.ravel() != 0) & (good_back.ravel() != 0)
    consistent &= np.linalg.norm(back[:,0]-points[:,0], axis=1) <= 2.
    return {k: p for k,p,ok in zip(ids, next_pts[:,0], consistent) if ok and np.isfinite(p).all()}


def rgb_point(bundle, frame, region, anchor):
    proposed = samples(frame, region)
    if proposed is None:
        return None, "small_or_narrow_mask"
    xy, features = proposed
    scores = bundle["model"].predict(features)
    accepted = scores >= bundle["threshold"]
    if not accepted.any():
        return None, "low_predicted_clearance"
    ranking = scores.copy()
    if anchor is not None:
        # Prioritize clearance. Among similar candidates prefer the tracked surface position.
        ranking -= .35 * np.minimum(.5, np.linalg.norm(xy - anchor, axis=1) / max(region[1].shape))
    ranking[~accepted] = -np.inf
    i = int(ranking.argmax())
    return dict(xy_px=xy[i].tolist(), predicted_margin_fraction=float(scores[i])), None


def metric_point(bundle, frame_region, depth, focal, demo, settings, allow_contact=True):
    from suction import pick
    (left,top), mask = frame_region
    h,w = mask.shape
    window = depth[top:top+h,left:left+w]
    contact = (pick(bundle, mask.astype(bool), window, focal, left, top) if allow_contact
               else dict(status="hold", xy_px=None, cup_mm=bundle["cup_mm"]))
    size = demo.measure_region(mask.astype(bool), left, top, window, depth.shape, focal, settings)
    diameter = size.get("diameter_mm")
    mass = settings["weight_a"] * diameter ** settings["weight_b"] if diameter else None
    contact.update(diameter_mm=diameter, estimated_weight_g=mass,
                   estimated_weight_force_n=mass * .00980665 if mass else None,
                   suction_force=required(mass))
    return contact


def draw_track(frame, row, region, contact):
    (left, top), mask = region
    xy = contact.get("xy_px")
    blocked = contact["view_action"] == "blocked"
    color = (219,233,53) if xy else ((48,139,246) if blocked else (155,151,147))
    for c in row["contours"]:
        if len(c) >= 3:
            cv2.polylines(frame, [np.asarray(c, np.int32)], True, color, 1, cv2.LINE_AA)
    label = f"#{row['track']}"
    if not xy:
        label += " BLOCK" if blocked else " VIEW"
    if xy and contact.get("diameter_mm"):
        label += f" {contact['diameter_mm']:.0f}mm {contact['estimated_weight_g']:.0f}g"
        if contact.get("suction_force"):
            label += f" {contact['suction_force']['required_force_n']:.0f}N"
    pos = (max(2,left), max(15,top+13))
    cv2.putText(frame,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.47,(16,22,20),3,cv2.LINE_AA)
    cv2.putText(frame,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.47,(245,250,248),1,cv2.LINE_AA)
    if xy:
        pt = tuple(xy)
        if "radius_px" in contact:
            cv2.circle(frame,pt,round(contact["radius_px"]),color,2,cv2.LINE_AA)
        cv2.circle(frame,pt,7,(16,33,30),-1,cv2.LINE_AA)
        cv2.circle(frame,pt,5,color,-1,cv2.LINE_AA)
        cv2.circle(frame,pt,2,(255,255,255),-1,cv2.LINE_AA)


def video_header(width, mode):
    header = Image.new("RGB", (width,56), "#162226")
    pen = ImageDraw.Draw(header)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 20)
        small = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 14)
        title = "현재 시점에서 본 사과 흡착 후보"
        note = "점 = 접촉 후보   ·   BLOCK = 접근 보류   ·   VIEW = 재확인"
        if mode == "rgbd":
            note += "   ·   원 = 실험용 30 mm 컵"
    except OSError:
        font = small = ImageFont.load_default()
        title = "Apple contact candidates"
        note = "Point = proposal / BLOCK = obstructed / VIEW = recheck"
    pen.text((14,2),title,font=font,fill="#f0fafb")
    pen.text((14,30),note,font=small,fill="#d6ece6")
    return cv2.cvtColor(np.asarray(header), cv2.COLOR_RGB2BGR)


def run(args):
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {args.video}")
    fps, n, w, h = [cap.get(v) for v in (cv2.CAP_PROP_FPS,cv2.CAP_PROP_FRAME_COUNT,
                                          cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
    n,w,h = int(n),int(w),int(h)
    meta = json.loads(args.tracks.with_suffix(".meta.json").read_text(encoding="utf-8-sig"))
    mw, mh = meta["width"], meta["height"]
    if min(w,h,n,mw,mh) <= 0 or abs(w*mh/h-mw) > 2 or meta["frames"] != n or abs(meta["fps"]-fps) > .02:
        raise ValueError("Video aspect ratio, frame count or rate differ from the track metadata")
    if meta.get("video") and Path(meta["video"]).name != args.video.name:
        raise ValueError("Use the same video recorded in the track metadata")
    if bool(args.depth_dir) != bool(args.focal_px) or (args.focal_px is not None and not (0 < args.focal_px < float("inf"))):
        raise ValueError("Supply aligned depth maps in metres and positive focal length together")
    mode = "rgbd" if args.depth_dir else "rgb"
    tracks = rows_by_frame(args.tracks)
    if (mw,mh) != (w,h):
        # The existing detector tracks a resized video with the long side at 1280 px.
        # Restore original pixel centres so depth, focal length and output coordinates agree.
        scale = np.array([w/mw, h/mh])
        for batch in tracks.values():
            rescale_contours(batch,scale)
    if any(k < 0 or k >= n for k in tracks):
        raise ValueError("Track frame outside video")
    demo = settings = None
    view_model = joblib.load(HERE / "view_gate.joblib")
    if mode == "rgb":
        bundle = joblib.load(HERE / "video_ranker.joblib")
        if tuple(bundle["features"]) != FEATURES:
            raise ValueError("RGB model feature mismatch")
    else:
        from suction import load_ranker
        sys.path.insert(0,str(HERE.parent))
        import demo
        settings = dict(demo.load_settings(), supplement=True, diameter_method="shape")
        bundle = load_ranker()

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    work_video = out.with_suffix(".partial.mp4")
    work_points = out.with_suffix(".partial.jsonl")
    cmd = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
           "-s",f"{w}x{h+56}","-r",str(fps),"-i","-","-an","-c:v","libx264","-threads","3",
           "-preset","veryfast","-crf","20","-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(work_video)]
    counts = Counter(frames=0)
    base_header = video_header(w, mode)
    issued_ids = set()
    previous, anchors, last_clear = None, {}, set()
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer, work_points.open("w",encoding="utf-8") as stream:
            for k in range(n):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {k}")
                gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                next_anchors = flow_positions(previous,gray,anchors) if mode == "rgb" else {}
                depth = None
                if args.depth_dir:
                    depth = np.load(args.depth_dir / f"{k:06}.npy", allow_pickle=False)
                    if depth.shape != (h,w):
                        raise ValueError(f"Unaligned depth at frame {k}")
                result = []
                annotated = frame.copy()
                current_ids, clear_ids, anchors = set(), set(), {}
                rows = tracks.get(k,[])
                regions = [crop_mask(row["contours"],frame.shape) for row in rows]
                decisions = screen(frame,rows,regions,view_model)
                for row,region,decision in zip(rows,regions,decisions):
                    tid = int(row["track"])
                    if tid in current_ids:
                        raise ValueError(f"Duplicate track {tid} at frame {k}")
                    current_ids.add(tid)
                    contact = dict(status="hold", xy_px=None, reason="empty_mask")
                    if region is not None:
                        if decision["action"] == "propose":
                            clear_ids.add(tid)
                        allow_contact = tid in last_clear and tid in clear_ids
                        if mode == "rgbd":
                            contact = metric_point(bundle,region,depth,args.focal_px,demo,settings,allow_contact)
                        if decision["action"] != "propose":
                            contact["reason"] = ("likely_visual_obstruction" if decision["action"] == "blocked"
                                                 else "uncertain_view")
                        elif not allow_contact:
                            contact["reason"] = "await_consecutive_clear_view"
                        elif mode == "rgb":
                            pick, reason = rgb_point(bundle, frame, region, next_anchors.get(tid))
                            if pick is None:
                                contact["reason"] = reason
                            else:
                                contact = dict(status="candidate",reason=None,**pick)
                    contact["view_action"] = decision["action"]
                    contact["view_scores"] = decision["scores"]
                    counts["view_" + decision["action"]] += 1
                    if region is not None:
                        draw_track(annotated,row,region,contact)
                    if contact["xy_px"] is not None:
                        anchors[tid] = contact["xy_px"]
                        issued_ids.add(tid)
                    counts[contact["status"]] += 1
                    result.append(dict(track=tid,**contact))
                header = base_header.copy()
                detail = f"{k/fps:05.2f} s    #{k:03}    {len(anchors)}/{len(result)}"
                if w >= 620:
                    cv2.putText(header,detail,(w-265,35),cv2.FONT_HERSHEY_SIMPLEX,.62,(216,234,227),1,cv2.LINE_AA)
                writer.stdin.write(np.vstack((header,annotated)).tobytes())
                stream.write(json.dumps(dict(frame=k,time_s=k/fps,mode=mode,apples=result),allow_nan=False)+"\n")
                counts["frames"] += 1
                counts["frames_with_candidate"] += bool(anchors)
                previous, last_clear = gray, clear_ids
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("Video encoding failed")
        work_points.replace(out.with_suffix(".jsonl"))
        work_video.replace(out)
    finally:
        cap.release()
        work_points.unlink(missing_ok=True)
        work_video.unlink(missing_ok=True)
    report = dict(video=args.video.name, mode=mode, fps=fps, width=w, height=h, header_px=56,
                  tracks_with_candidate=len(issued_ids), **counts)
    out.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True, help="track_ripeness.py JSONL with adjacent .meta.json")
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 (JSONL and JSON use the same stem)")
    parser.add_argument("--depth-dir", type=Path, help="Aligned per-frame depth maps in metres, 000000.npy onwards")
    parser.add_argument("--focal-px", type=float)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".mp4" or args.out.resolve() == args.video.resolve() or args.out.with_suffix(".jsonl").resolve() == args.tracks.resolve():
        parser.error("--out must be a distinct MP4 and must not overwrite the input tracks")
    with threadpool_limits(limits=2):
        run(args)


if __name__ == "__main__":
    main()
