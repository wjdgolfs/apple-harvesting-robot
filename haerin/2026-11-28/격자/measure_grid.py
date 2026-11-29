"""Measure the distance between two image points lying in a physical checkerboard plane."""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PATTERN = (7, 5)  # internal corners on an 8 by 6 square board


def project(points, matrix):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)


def measure(image, endpoints, square_mm):
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("square spacing in millimetres must be positive")
    points = np.asarray(endpoints, dtype=np.float64)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("two finite pixel positions are required")
    if (points < 0).any() or (points > np.array(image.size) - 1).any():
        raise ValueError("endpoint outside the original image")
    gray = np.asarray(image.convert("L"))
    ok, pixel = cv2.findChessboardCornersSB(gray, PATTERN)
    if not ok:
        raise ValueError("expected 7 x 5 internal corners; show the entire board and its light margin")
    world = np.array([(x, y) for y in range(PATTERN[1]) for x in range(PATTERN[0])], np.float64) * square_mm
    mapping, _ = cv2.findHomography(pixel.reshape(-1, 2), world, method=0)
    if mapping is None:
        raise ValueError("cannot fit a plane to the detected corners")
    fitted = project(world, np.linalg.inv(mapping))
    residuals = fitted - pixel.reshape(-1, 2)
    coordinates = project(points, mapping)
    result = {
        "square_spacing_mm": square_mm, "corners": len(world), "pixel_endpoints_xy": points.tolist(),
        "measured_length_mm": float(np.linalg.norm(coordinates[1] - coordinates[0])),
        "corner_reprojection_rms_px": float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))),
    }
    return result, pixel.reshape(-1, 2)


def diagram(scene, endpoints, corners, result):
    canvas = Image.new("RGB", (scene.width, scene.height + 140), "#F7F7F1")
    canvas.paste(scene.convert("RGB"), (0, 100))
    draw = ImageDraw.Draw(canvas)
    fontpath = Path("C:/Windows/Fonts/malgun.ttf")
    def font(size):
        return ImageFont.truetype(str(fontpath) if fontpath.exists() else "DejaVuSans.ttf", size)
    draw.text((32, 10), "합성 격자판에서 50 mm 선분 측정", font=font(32), fill="#153B2D")
    draw.text((34, 63), "실제 간격 10 mm로 설정한 격자  ·  검출한 교점 35개", font=font(19), fill="#375748")
    for x, y in corners:
        draw.ellipse((x-3,y+97,x+3,y+103), fill="#72CE9A", outline="#1B4C3A")
    segment = [(x, y+100) for x, y in endpoints]
    draw.line(segment, fill="#E96623", width=5)
    for x,y in segment:
        draw.ellipse((x-8,y-8,x+8,y+8), outline="white", fill="#DD572A", width=2)
    x = sum(v[0] for v in segment)/2
    y = sum(v[1] for v in segment)/2
    draw.rectangle((x-10,y-48,x+138,y-9), fill="#193E33")
    draw.text((x-2,y-46), f"{result['measured_length_mm']:.2f} mm", font=font(22), fill="white")
    draw.text((32,canvas.height-33), "주황 선분은 격자와 같은 평면에 있습니다. 합성 영상에서 좌표 변환을 시험한 예입니다.",
              font=font(15), fill="#375748")
    return canvas


def synthetic(out):
    out.mkdir(parents=True,exist_ok=True)
    px = 8
    board = np.full((60*px+1, 80*px+1), 235, np.uint8)
    for row in range(6):
        for col in range(8):
            if (col+row)%2 == 0:
                board[row*80:(row+1)*80,col*80:(col+1)*80] = 32
    rect = np.float32([[0,0],[80,0],[80,60],[0,60]])
    poses = [
        [[102,69],[684,112],[629,437],[167,362]],
        [[158,95],[631,54],[705,402],[98,431]],
        [[155,53],[651,134],[586,409],[203,375]],
    ]
    mark = np.array([[17.3,12.5],[57.3,42.5]])  # 40 by 30 mm, measured endpoints are not calibration corners
    results = []
    for i, pose in enumerate(poses,1):
        physical_to_image = cv2.getPerspectiveTransform(rect,np.float32(pose))
        board_px_to_mm = np.diag([1/px,1/px,1])
        gray = cv2.warpPerspective(board,physical_to_image @ board_px_to_mm,(800,475),borderValue=235)
        scene = Image.fromarray(gray).convert("RGB")
        endpoints = np.rint(project(mark,physical_to_image)).astype(int)
        draw = ImageDraw.Draw(scene)
        for x,y in endpoints:
            draw.ellipse((x-3,y-3,x+3,y+3),fill="#EB672E")
        result,corners = measure(scene,endpoints,10.0)
        result.update(pose=i, known_length_mm=50.0, absolute_error_mm=abs(result["measured_length_mm"]-50.0))
        results.append(result)
        if i==1:
            scene.save(out/"합성격자_입력.png")
            diagram(scene,endpoints,corners,result).save(out/"합성격자_검증.png")
    (out/"합성격자_결과.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    return results


def main():
    parser=ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    trial=modes.add_parser("selftest")
    trial.add_argument("--out",type=Path,default=Path(__file__).parent)
    real=modes.add_parser("measure")
    real.add_argument("image",type=Path)
    real.add_argument("--points",type=float,nargs=4,required=True,metavar=("X1","Y1","X2","Y2"))
    real.add_argument("--square-mm",type=float,default=10.0)
    args=parser.parse_args()
    if args.mode=="selftest":
        results=synthetic(args.out)
        if any(r["absolute_error_mm"]>0.5 for r in results):
            raise RuntimeError("50 mm synthetic reference is off by more than 0.5 mm")
        print(json.dumps(results,indent=2))
    else:
        with Image.open(args.image) as image:
            result,_=measure(image,np.reshape(args.points,(2,2)),args.square_mm)
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
