"""Compare a correctly read and a difficult held-out frame with the original boxes."""

from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from score import CACHE, ROOT, evaluate, load

INK = "#163135"
MUTED = "#425D5D"
EMERALD = "#04735E"
RUST = "#AC441B"
BG = "#F5F6F2"


def font(size, bold):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    if Path("C:/Windows/Fonts", name).is_file():
        return ImageFont.truetype(str(Path("C:/Windows/Fonts", name)), size)
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def timecode(minute):
    return "chưa đạt" if minute is None else f"{minute // 60}h{minute % 60:02d}"


def tile(result, t):
    dish, frames, _, (truth, pred, _, observed, confirmed, pairs) = result
    frame = frames[t]
    photo = Image.open(CACHE / frame["file"]).convert("RGB")
    page = Image.new("RGB", (1312, 1008), BG)
    draw = ImageDraw.Draw(page)

    def label(x, y, s, size, b=False, c=INK):
        draw.text((x, y), s, font=font(size, b), fill=c, anchor="lm")

    label(24, 37, f"Đĩa {dish['dish']}    /    {timecode(frame['minutes'])}", 30, True)
    label(668, 37, "Xanh • nảy mầm      Trắng • chưa      Cam • cần xem lại", 20, c=MUTED)
    label(24, 89, f"Nhãn gốc    {frame['ref']}/{frame['ref_total']} hạt", 24, True, INK)
    label(
        668, 89, f"Đã xác nhận    {frame['confirmed']}/{frame['pred_total']} hạt", 24, True, EMERALD
    )
    for x in [24, 668]:
        page.paste(photo, (x, 118))

    def box(x, b, on, issue):
        y1, x1, y2, x2 = [round(z * 624) for z in b[:4]]
        corners = (x + x1, 118 + y1, x + x2, 118 + y2)
        draw.rectangle(corners, outline=INK, width=5)
        draw.rectangle(corners, outline="#56FFD0" if on else "#F9FBFC", width=3)
        if issue:
            draw.rectangle((x + x1 - 6, 112 + y1, x + x2 + 6, 124 + y2), outline="#FF9E45", width=4)

    active = {j: confirmed[t, slot] for slot, j in observed[t].items()}
    by_truth = pairs[t]
    disputed = {
        i
        for i, b in enumerate(truth[t])
        if i not in by_truth or active.get(by_truth[i]) != (b[4] == 2)
    }
    for i, b in enumerate(truth[t]):
        box(24, b, b[4] == 2, i in disputed)
    reverse = {j: i for i, j in by_truth.items()}
    for j, b in enumerate(pred[t]):
        box(668, b, active.get(j, False), j not in reverse or reverse[j] in disputed)

    label(24, 775, "Tỷ lệ theo giờ", 23, True)
    label(323, 775, "Nhãn  •  50% tại " + timecode(dish["t50_ref_min"]), 21, True, INK)
    label(730, 775, "Ước tính  •  50% tại " + timecode(dish["t50_pred_min"]), 21, True, EMERALD)
    for v in (0, 50, 100):
        label(25, 921 - v, f"{v}%", 15, c=MUTED)
        draw.line((93, 921 - v, 1245, 921 - v), fill="#B6C7C3")
    for h in range(0, 49, 6):
        label(83 + h * 24, 941, f"{h}h", 15, c=MUTED)
    for key, n, color, w in [("ref", "ref_total", INK, 6), ("confirmed", "pred_total", EMERALD, 3)]:
        coords = [(93 + 12 * i, 921 - round(100 * f[key] / f[n])) for i, f in enumerate(frames)]
        draw.line(coords, fill=color, width=w)
    draw.line((93 + 12 * t, 805, 93 + 12 * t, 928), fill=RUST, width=2)
    label(
        24,
        980,
        f"{frame['file']}    •    Ảnh và nhãn © Genze & Grimm, 2020, CC BY 4.0"
        "    •    VisionForge thêm khung và biểu đồ.",
        16,
        c=MUTED,
    )
    return page


def preview(result):
    stream = imageio_ffmpeg.write_frames(
        str(ROOT / "review.mp4"),
        (1312, 1008),
        fps=5,
        codec="libx264",
        output_params=["-movflags", "+faststart", "-threads", "3"],
        ffmpeg_log_level="error",
    )
    stream.send(None)
    try:
        for t in range(len(result[1])):
            stream.send(tile(result, t).tobytes())
    finally:
        stream.close()


def main():
    results = [evaluate(name, rows) for name, rows in load("test").items()]
    good = []
    bad = []
    cancellation = []
    for r in results:
        dish, frames, _, _ = r
        for t, f in enumerate(frames):
            if f["compared_seeds"] == f["ref_total"] == f["pred_total"]:
                if f["wrong_seeds"] == 0:
                    good.append((abs(0.5 - f["ref"] / dish["n_ref"]), r, t))
                elif f["ref"] == f["confirmed"]:
                    cancellation.append((f["wrong_seeds"], r, t))
            bad.append((abs(f["rate_error_pp"]), r, t))
    for stem, which, choices in [
        ("correct", min, good),
        ("error", max, bad),
        ("cancelled", max, cancellation),
    ]:
        if not choices:
            continue
        _, res, t = which(choices, key=lambda item: item[0])
        print(stem, res[1][t])
        tile(res, t).save(ROOT / f"{stem}.jpg", quality=92, subsampling=0)
    # First test dish by filename, independent of its measured performance.
    preview(results[0])


if __name__ == "__main__":
    main()
