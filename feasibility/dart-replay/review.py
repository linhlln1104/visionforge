"""Only this pass reads dart labels. Never use these labels to calibrate the board."""

import csv

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from trial import GROUPS, HERE, ROOT, SECTORS, mapped, output, predict, score, start


def compare_board(orient):
    """Compare estimated homographies with the named outer crossings after inference."""
    rows = []
    rays = [f"Between{x}And{SECTORS[(i + 1) % 20]}" for i, x in enumerate(SECTORS)]
    theta = np.deg2rad(9 + 18 * np.arange(20))
    expected = 170 * np.column_stack([np.sin(theta), -np.cos(theta)])
    for g in range(3, len(GROUPS)):
        transforms = next(predict(g, orient))[1]
        cameras = yaml.safe_load((ROOT / GROUPS[g] / "data.yaml").read_text())["cameras"]
        for H, camera in zip(transforms, cameras, strict=True):
            outer = {
                v["radial_wire"]: v["position"]
                for v in camera["board_points"]["crossings"]
                if v["ring_wire"] == "DoubleOuter"
            }
            px = np.array([[outer[r][d] for d in ("x", "y")] for r in rays])
            errors = np.linalg.norm(mapped(H, px) - expected, axis=1)
            for ray, err in zip(rays, errors, strict=True):
                rows.append(dict(group=g, camera=camera["name"], ray=ray, error_mm=round(err, 5)))
    output(rows, HERE / "crossings.csv")
    print("outer grid, p50/p95/max", np.percentile([r["error_mm"] for r in rows], [50, 95, 100]))


def evaluate():
    with (ROOT / "predictions.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        g = int(row["group"])
        step = row["step"]
        if step.startswith("throw"):
            meta = yaml.safe_load((ROOT / GROUPS[g] / "data.yaml").read_text(encoding="utf-8"))
            label = meta["dart_throws"][int(step[-1]) - 1]
            row["reference"] = label["hit"]["score"]
            row["source"] = label["source"]
        else:
            row["reference"] = ""
            row["source"] = "takeout"
        for mode in ["single", "multi"]:
            if row[mode + "_state"] != "accept":
                result = "hold" if row["reference"] else "skip"
            elif not row["reference"]:
                result = "extra"
            else:
                tag = row[mode]
                points = 0 if tag == "OUT" else int(tag[1:]) * dict(B=1, S=1, T=3, D=2)[tag[0]]
                result = "same" if points == row["reference"] else "different"
            row[mode + "_result"] = result
    output(rows, HERE / "scores.csv")


def font(size):
    for name in ("segoeuib.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw(g, step, maps, tips, decision, file, title):
    background = "#0c2431"
    color = "#67e4c4" if decision[2] == "accept" else "#ffcb78"
    image = Image.new("RGB", (1200, 716), background)
    d = ImageDraw.Draw(image)
    d.text((24, 18), title, font=font(32), fill=color)
    before = 3 if step.startswith("takeout") else int(step[-1]) - 1
    points = [v for v in tips if v is not None]
    for i, tip in enumerate(tips):
        left = 24 + i * 390
        tag = score(tip)[0] if tip is not None else "chưa rõ"
        d.text((left, 77), f"Góc {i}    /    {tag}", font=font(24), fill="#ffffff")
        center = tip if tip is not None else np.median(points, axis=0) if points else np.zeros(2)
        xy = mapped(np.linalg.inv(maps[i]), center[None, :])[0]
        for j, key in enumerate((f"throw-{before}", step)):
            frame = cv2.imread(str(ROOT / GROUPS[g] / f"{key}-device-{i}.jpg"))
            scale = 1.7 if points else 0.42
            target = np.array([186.0, 124.0])
            affine = np.column_stack((scale * np.eye(2), target - xy * scale))
            crop = cv2.warpAffine(frame, affine, (372, 248))
            if j == 1 and tip is not None:
                for bgr, w in [((17, 23, 28), 5), ((255, 232, 85), 3)]:
                    cv2.circle(crop, (186, 124), 24, bgr, w, cv2.LINE_AA)
            y = 122 + j * 260
            image.paste(Image.fromarray(crop[:, :, ::-1]), (left, y))
            d.rectangle((left, y, left + 92, y + 31), fill=background)
            d.text((left + 6, y + 2), "Trước" if j == 0 else "Sau", font=font(18), fill="white")
    name = "rút phi tiêu" if step.startswith("takeout") else "mũi " + step[-1]
    caption = (
        "Vòng xanh chỉ vị trí mới mà từng góc máy đề xuất."
        if points
        else "Hai phi tiêu nằm sát nhau. So sánh phần đuôi trước và sau."
    )
    d.text(
        (24, 645),
        f"Nhóm {g}  /  {name}     ·     {caption}",
        font=font(20),
        fill="#adc9d6",
    )
    d.text(
        (24, 679),
        "Ảnh gốc của Ercan Akyürek  ·  Dartscribe  ·  CC BY-SA 4.0  ·  Đã cắt và chú thích",
        font=font(16),
        fill="#a5bdca",
    )
    image.save(HERE / file, quality=91)


if __name__ == "__main__":
    evaluate()
    orient = start("orientation")
    compare_board(orient)
    for g, j, name, title in [
        (3, 2, "dispute.jpg", "Cần xem lại   /   Hai góc báo 11, một góc báo 14"),
        (4, 3, "spread.jpg", "Cần xem lại   /   Hai góc chỉ hai vị trí cách xa nhau"),
        (5, 1, "clear.jpg", "Cả ba góc cùng báo 25 điểm"),
        (2, 4, "takeout.jpg", "Đang rút phi tiêu   /   Góc 0 vẫn báo thêm 20 điểm"),
        (8, 2, "wire.jpg", "Cần xem lại   /   Ba góc cùng báo 5 nhưng mũi ở sát dây"),
        (7, 2, "miss.jpg", "Thiếu dữ liệu   /   Không góc nào tách được mũi mới"),
    ]:
        step, maps, tips, _, multi = list(predict(g, orient))[j - 1]
        draw(g, step, maps, tips, multi, name, title)
