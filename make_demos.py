"""Synchronize the supplied simulator recordings, preserving the GIF frame delays."""

import argparse
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageSequence

ROOT = Path(__file__).resolve().parent
TICKS = 200
FRAME_MS = 50
NAVY = "#162e48"
BLUE = "#205ab4"
TEAL = "#007768"
MUTED = "#48607a"
LIGHT = "#f2f6fb"
BORDER = "#d2deeb"


@lru_cache
def font(size, bold=False):
    from matplotlib import font_manager

    spec = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(spec), size)


def label(draw, xy, text, size, fill=NAVY, bold=False, anchor="lm"):
    draw.text(xy, text, font=font(size, bold), fill=fill, anchor=anchor)


def read_clip(path):
    """Expand merged identical frames to 20 Hz. MPC also saves the post-step image."""
    frames = []
    with Image.open(path) as gif:
        if gif.size != (84, 84):
            raise ValueError(f"Expected an 84 × 84 recording: {path}")
        for image in ImageSequence.Iterator(gif):
            delay = image.info["duration"]
            if delay < FRAME_MS or delay % FRAME_MS:
                raise ValueError(f"Unexpected frame duration: {delay} ms")
            frames.extend([image.convert("RGB")] * (delay // FRAME_MS))
    if path.name.startswith("mpc_"):
        frames.pop()
    if not 1 <= len(frames) <= TICKS:
        raise ValueError(f"Unexpected duration: {path}")
    return frames


def scene(canvas, frame, left, top, scale):
    """Enlarge the original pixels and annotate the track without changing the pose."""
    crop = frame.crop((0, 21, 84, 63))
    large = crop.resize((84 * scale, 42 * scale), Image.Resampling.NEAREST)
    mask = large.getchannel("G").point(lambda p: 255 if p < 255 else 0)
    draw = ImageDraw.Draw(canvas)
    y = top + 21 * scale
    draw.line((left + 7 * scale, y, left + 77 * scale, y), "#a9bbcf", 2)
    for tick in (7, 42, 77):
        draw.line((left + tick * scale, y - 5, left + tick * scale, y + 5), MUTED, 2)
    canvas.paste(large, (left, top), mask)


def tip(frame):
    """Approximate vertical tip displacement from the red silhouette's bounding box."""
    red = frame.getchannel("R").point(lambda p: 255 if p == 200 else 0)
    _, top, _, bottom = red.getbbox()
    return 84 - top - bottom


def comparison(a, b):
    if len(a) != TICKS or len(b) != TICKS or a[0].tobytes() != b[0].tobytes():
        raise ValueError("The comparison needs two complete clips with matching first frames")
    base = Image.new("RGB", (1000, 492), LIGHT)
    draw = ImageDraw.Draw(base)
    label(draw, (24, 30), "Same start, two ways to learn", 23, bold=True)
    panels = [
        (16, "Behavior cloning", "Expert demonstrations only", BLUE, a),
        (508, "DAgger", "Expert corrections on learner visits", TEAL, b),
    ]
    for left, name, note, color, clip in panels:
        draw.rounded_rectangle((left, 60, left + 476, 476), radius=14, fill="white", outline=BORDER)
        label(draw, (left + 22, 88), name, 24, color, True)
        label(draw, (left + 22, 117), note, 17, MUTED)
        label(draw, (left + 22, 354), "Pole tip height", 16, NAVY, True)
        label(draw, (left + 454, 354), "estimated from pixels", 14, MUTED, anchor="rm")
        for height, text in [(382, "Up"), (450, "Down")]:
            label(draw, (left + 63, height), text, 14, MUTED, anchor="rm")
            draw.line((left + 76, height, left + 454, height), BORDER)
        draw.line((left + 76, 416, left + 454, 416), LIGHT, 2)
    curves = [[], []]
    for i in range(TICKS):
        canvas = base.copy()
        draw = ImageDraw.Draw(canvas)
        label(draw, (976, 30), f"{i / 20:05.2f} s  /  10 s", 19, MUTED, True, "rm")
        for curve, (left, _, _, color, frames) in zip(curves, panels):
            scene(canvas, frames[i], left + 28, 130, 5)
            x = left + 76 + round(i * 378 / (TICKS - 1))
            y = 416 - round(2.4 * tip(frames[i]))
            curve.append((x, y))
            draw.line(curve, color, 3, joint="curve")
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        yield canvas


def grid(panels, title):
    """Put all sweep settings on the same clock. Mark and freeze early exits."""
    height = 60 + 194 * (len(panels) // 3)
    base = Image.new("RGB", (990, height), LIGHT)
    draw = ImageDraw.Draw(base)
    label(draw, (20, 30), title, 23, bold=True)
    for j, (text, frames) in enumerate(panels):
        x, y = 12 + 326 * (j % 3), 60 + 194 * (j // 3)
        draw.rounded_rectangle((x, y, x + 314, y + 182), radius=12, fill="white", outline=BORDER)
        label(draw, (x + 157, y + 27), text, 18, BLUE if len(panels) == 6 else TEAL, True, "mm")
    for i in range(TICKS):
        canvas = base.copy()
        draw = ImageDraw.Draw(canvas)
        label(draw, (968, 30), f"{i / 20:05.2f} s  /  10 s", 19, MUTED, True, "rm")
        for j, (_, frames) in enumerate(panels):
            x, y = 12 + 326 * (j % 3), 60 + 194 * (j // 3)
            scene(canvas, frames[min(i, len(frames) - 1)], x + 31, y + 46, 3)
            if i >= len(frames):
                draw.rounded_rectangle((x + 15, y + 78, x + 299, y + 129), radius=8, fill="#ffefe4")
                label(
                    draw,
                    (x + 157, y + 103),
                    f"Exited at {len(frames) / 20:.2f} s",
                    17,
                    "#903a11",
                    True,
                    "mm",
                )
        yield canvas


def save_gif(images, path):
    images = iter(images)
    first = next(images)
    # Use one palette across frames so static text and thin lines remain stable.
    swatch = first.copy()
    draw = ImageDraw.Draw(swatch)
    for j, color in enumerate(["#ffefe4", "#903a11", BLUE, TEAL, "#c83c3c", "#505050"]):
        draw.rectangle((j * 20, 0, j * 20 + 19, 19), fill=color)
    palette = swatch.quantize(colors=128)

    def index(im):
        return im.quantize(palette=palette, dither=Image.Dither.NONE)

    index(first).save(
        path,
        save_all=True,
        append_images=map(index, images),
        loop=0,
        duration=FRAME_MS,
        optimize=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "docs/recordings")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/media")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def clip(name):
        return read_clip(args.source / f"{name}.gif")

    save_gif(comparison(clip("bc"), clip("dagger_b0.5_r8")), args.out / "imitation.gif")
    starts = [("Near bottom · seed 0", clip("mpc_default"))]
    starts.extend((f"Random start · seed {i}", clip(f"mpc_random_{i}")) for i in range(5))
    save_gif(grid(starts, "MPC from six initial states"), args.out / "planner.gif")
    sweep = [
        (f"β = {beta}   ·   {k} rounds", clip(f"dagger_b{beta}_r{k}"))
        for beta in ("0", "0.5", "0.8")
        for k in (3, 5, 8)
    ]
    save_gif(grid(sweep, "DAgger on the same validation start"), args.out / "aggregation.gif")


if __name__ == "__main__":
    main()
