"""Render the Korean evaluation video directly from saved masks, RGB-D results and verified figures."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))  # images, not in Git
FONT = "C:/Windows/Fonts/malgun.ttf"
BOLD = "C:/Windows/Fonts/malgunbd.ttf"
W, H, FPS = 1280, 720, 12
PAPER, INK, SUB, TEAL, RUST = "#F8F7F1", "#153C2D", "#465E51", "#176F52", "#A7432D"
PHOTO_CREDIT = "사진과 윤곽 주석  Gené-Mola 외, AmodalAppleSize_RGB-D (CC BY 4.0)  ·  사진을 잘라 윤곽과 수치를 표시"


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def text(canvas, xy, wording, size=26, color=INK, bold=False):
    ImageDraw.Draw(canvas).multiline_text(xy, wording, font=ImageFont.truetype(BOLD if bold else FONT, size),
                                         fill=color, spacing=9)


def page(title, sub):
    canvas = Image.new("RGB", (W, H), PAPER)
    text(canvas, (47, 21), "사과 수확 로봇  /  13주차 검증 시연", 18, TEAL, True)
    text(canvas, (45, 54), title, 42, INK, True)
    text(canvas, (47, 121), sub, 23, SUB)
    ImageDraw.Draw(canvas).line((47, 168, 1230, 168), fill="#BECBC1", width=2)
    return canvas


def footer(canvas, note):
    ImageDraw.Draw(canvas).line((47, 650, 1230, 650), fill="#C4CFC4")
    text(canvas, (47, 669), note, 16, SUB)


def scene(image_name):
    for split in ("test","val","train"):
        path = DATA / "ripeness" / split / "images" / image_name
        if path.exists():
            return Image.open(path).convert("RGB")
    raise FileNotFoundError(image_name)


def mask_of(instance,size):
    result = Image.new("L",size)
    pts = [tuple(v) for v in instance["polygon"]]
    ImageDraw.Draw(result).polygon(pts,fill=255)
    return np.asarray(result) > 0


def painted(image,masks,colors):
    rgb=np.array(image,dtype=np.float32)
    for mask,color in zip(masks,colors):
        tone=np.array(color,dtype=np.float32)
        rgb[mask]=.53*rgb[mask]+.47*tone
        edge=cv2.morphologyEx(mask.astype("uint8"),cv2.MORPH_GRADIENT,np.ones((4,4),np.uint8)).astype(bool)
        rgb[edge]=tone
    return Image.fromarray(rgb.clip(0,255).astype(np.uint8))


def draw_crop(canvas, image, box, coords):
    x,y,w,h=coords
    crop=ImageOps.contain(image.crop(box),(w,h),Image.Resampling.LANCZOS)
    canvas.paste(crop,(x+(w-crop.width)//2,y+(h-crop.height)//2))


def put_rgb(canvas,image,coords):
    draw_crop(canvas,image,(137,137,1161,1161),coords)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",type=Path,default=RUN.parents[1])
    ap.add_argument("--out",type=Path,default=HERE/"사과_외곽선과_측정_검증.mp4")
    args=ap.parse_args()
    gt_dir=RUN/"통합"/"주석윤곽"
    pred_dir=args.project/"haerin"/"2026-11-16"/"통합데모"/"detections_coco_x-seg"
    comparison=read(RUN/"통합"/"COCO_윤곽비교"/"detection_comparison.json")
    frames=[]
    def add(img,seconds):
        frames.append((img,seconds))
    def inputs(stem):
        rgb=scene(stem+".png")
        gt=read(gt_dir/(stem+"_검출입력예시.json"))["instances"]
        pred=read(pred_dir/(stem+".json"))["instances"]
        return rgb,gt,pred
    stem="_MG_2724_16"
    rgb,gt,pred=inputs(stem)
    original=page("사진 한 장에서 무엇을 확인할 수 있을까?","선택한 RGB-D 정지 사진 5장을 사용한 재현 실험입니다.")
    put_rgb(original,rgb,(49,187,452,445))
    text(original,(562,215),"이 장면에서 확인할 세 가지",29,INK,True)
    text(original,(566,290),"어느 사과를 놓쳤는가",31)
    text(original,(566,355),"검출 윤곽이 과실 표면을 덮는가",31)
    text(original,(566,420),"예상 지름이 캘리퍼 값과 얼마나 다른가",27)
    text(original,(566,530),"모델은 저장된 COCO YOLOv8x-seg입니다.\n사진 사이에 같은 과실이 다시 보일 수 있습니다.",21,SUB)
    footer(original,PHOTO_CREDIT);add(original,5)

    all_gt=[mask_of(i,rgb.size) for i in gt]
    all_pred=[mask_of(i,rgb.size) for i in pred]
    truth_tone=(0,204,158); pred_tone=(255,152,70)
    plate=page("같은 장면에서 주석 8개 중 2개를 놓쳤습니다","두 윤곽 모두 잎에 가려지지 않고 보이는 사과 표면을 대상으로 합니다.")
    for x,label in [(46,"원본 사진"),(451,"사람이 그린 주석  8개"),(857,"모델이 예측한 윤곽  6개")]:
        text(plate,(x,191),label,24,INK,True)
        put_rgb(plate,rgb,(x,242,365,365))
    footer(plate,"화면  _MG_2724_16  /  입력 3개 패널은 같은 사진과 배율  /  일대일 매칭 기준은 마스크 IoU 0.5 이상")
    for j in range(1,7):
        reveal=plate.copy()
        for x,masks,tone in [(451,all_gt,truth_tone),(857,all_pred,pred_tone)]:
            pic=Image.blend(rgb,painted(rgb,masks,[tone]*len(masks)),j/6)
            put_rgb(reveal,pic,(x,242,365,365))
        add(reveal,0.25 if j<6 else 5.75)

    worst=min(comparison["apples"],key=lambda row:row["iou"])
    wrgb,wgt,wpred=inputs(Path(worst["image"]).stem)
    g=mask_of(next(v for v in wgt if v["id"]==worst["gt_id"]),wrgb.size)
    m=mask_of(next(v for v in wpred if v["id"]==worst["det_id"]),wrgb.size)
    yy,xx=np.nonzero(g|m)
    width=max(int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1))
    cx,cy=(xx.max()+xx.min())//2,(yy.max()+yy.min())//2
    radius=round(width*.73)
    box=(cx-radius,cy-radius,cx+radius,cy+radius)
    surface=page("겹침 기준을 통과한 사과에도 경계 오차가 남습니다","매칭된 29건 중 윤곽 겹침이 가장 낮은 한 건을 같은 크기로 확대했습니다.")
    for x,label,img in [(44,"원본",wrgb),(444,"주석과 예측이 다른 곳",painted(wrgb,[g&~m,m&~g],[truth_tone,pred_tone]))]:
        text(surface,(x,192),label,24,INK,True);draw_crop(surface,img,box,(x,238,359,359))
    text(surface,(846,243),f"마스크 IoU  {worst['iou']:.2f}",33,INK,True)
    text(surface,(846,334),"청록  주석에서 놓친 면적",23,TEAL,True)
    text(surface,(846,388),"주황  주석 밖으로 넘친 면적",23,RUST,True)
    text(surface,(846,481),f"사과 {worst['gt_id']}\n{worst['image'].removesuffix('.png')}",23,SUB)
    footer(surface,"사진 5장의 주석 36개 중 29개가 일치했습니다. 평균 IoU 0.80은 이 29개에 대한 값입니다.");add(surface,7)

    rows=[r for file in sorted(gt_dir.glob("*_결과.json")) for r in read(file)["apples"]]
    rows_norm=[r for r in rows if r["confidence"]!="참고"]
    rows_ref=[r for r in rows if r["confidence"]=="참고"]
    def mae(items):
        return sum(abs(r["diameter_mm"]-r["truth_diameter_mm"]) for r in items)/len(items)
    first="_MG_2669_18";rr,rg,_=inputs(first)
    record=next(r for r in read(gt_dir/(first+"_결과.json"))["apples"] if r["number"]==2)
    mask=mask_of(next(r for r in rg if r["id"]==record["id"]),rr.size)
    metric=page("보완 추정으로 값을 낸 뒤 실측 지름과 비교했습니다","사람이 그린 윤곽을 넣은 5장 · 36개 관측 · 같은 과실의 반복 관측 포함")
    put_rgb(metric,painted(rr,[mask],[(255,136,38)]),(47,206,392,392))
    text(metric,(452,208),f"2번 사과  ·  화면 경계에 걸림",27,INK,True)
    text(metric,(452,267),f"추정 지름   {record['diameter_mm']:.1f} mm",31)
    text(metric,(452,321),f"캘리퍼 실측   {record['truth_diameter_mm']:.1f} mm",31)
    text(metric,(452,378),f"예상 무게   {record['weight_g']:.0f} g",28)
    text(metric,(452,471),"5장 전체에서 관측한 지름 평균 절대오차",23,TEAL,True)
    text(metric,(452,522),f"기존 산출 {len(rows_norm)}건   {mae(rows_norm):.2f} mm      보완 {len(rows_ref)}건   {mae(rows_ref):.2f} mm",25)
    footer(metric,"과수원에는 실측 무게가 없습니다. 243 g은 실험실의 지름·무게 관계식으로 계산한 예상값입니다.");add(metric,8)

    mature=page("같은 과실도 사진 라벨이 엇갈립니다","과실 0153을 서로 다른 원본 프레임에서 찍은 두 사진입니다.")
    sheet=Image.open(RUN/"익음도"/"익음도_혼합라벨_실제사례.png")
    for x,box,lab,red in [(46,(255,324,427,496),"익음","49.6%"),(435,(677,324,849,496),"미숙","51.2%")]:
        draw_crop(mature,sheet,box,(x,200,335,335))
        text(mature,(x,549),f"사진 라벨   {lab}",25,INK,True)
        text(mature,(x,592),f"붉은 픽셀 비율   {red}",21,SUB)
    text(mature,(812,250),"같은 과실의 46개 영역 중\n24개에 익음 라벨",25,INK,True)
    text(mature,(812,387),"평가는 표면 착색 라벨로 합니다.\n수확 적기를 검증하려면 같은 과실의\n당도·경도 등 실측이 필요합니다.",21,SUB)
    footer(mature,"이미지  Gené-Mola 외 (CC BY 4.0)  /  착색 라벨  Zhu 외, Fuji-Ripeness-Size  /  붉은 비율은 같은 HSV 기준으로 계산");add(mature,7)

    scale=page("격자판은 실물 간격을 알아야 자가 됩니다","기존 실험은 사과 옆의 1유로 동전 지름 23.25 mm로 축척을 구했습니다.")
    board=Image.open(RUN/"격자"/"합성격자_검증.png")
    draw_crop(scale,board,(65,125,720,565),(46,195,577,413))
    text(scale,(661,220),"10 mm 격자 · 교점 35개",29,INK,True)
    text(scale,(662,298),"합성 장면의 같은 평면에서\n50 mm 선분을 49.94 mm로 복원",25)
    text(scale,(662,423),"실제 사과는 단면이 탁자보다 높습니다.\n같은 과실을 캘리퍼로 재어 동전과\n격자의 오차를 비교해야 합니다.",23,SUB)
    footer(scale,"그림은 원근 변환 검사용 합성 격자입니다. 이 수치는 실제 사과의 지름 정확도를 나타내지 않습니다.");add(scale,6)

    end=page("이번 시연에서 확인한 범위","같은 사진에서 판정·윤곽·실측을 따로 기록했습니다.")
    for y,num,label,detail in [
        (212,"29 / 36","주석과 매칭된 사과","선택한 5장의 주석 36개와 저장된 예측 31개를 비교했습니다."),
        (343,f"{len(rows_ref)}건","크기 보완 추정",f"주석 윤곽에서 경계·깊이를 보완한 지름의 실측 오차는 평균 {mae(rows_ref):.2f} mm입니다."),
        (474,"9.1%","익음도 보류","잘리지 않은 별도 평가 영역 1,873개 중 171개입니다. 미숙 기준은 0.54입니다.")]:
        text(end,(48,y),num,41,TEAL,True);text(end,(300,y+1),label,28,INK,True)
        text(end,(301,y+50),detail,22,SUB)
    footer(end,"영상 자료  AmodalAppleSize_RGB-D · Fuji-Ripeness-Size  /  개발 및 실험  Team.D_24");add(end,6)

    args.out.parent.mkdir(parents=True,exist_ok=True)
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
         "-s",f"{W}x{H}","-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-preset","fast",
         "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(args.out)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for frame,seconds in frames:
            packet=frame.tobytes()
            for _ in range(round(FPS*seconds)):
                proc.stdin.write(packet)
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("ffmpeg encoding failed")
    print(args.out)


if __name__=="__main__":
    main()
