"""Draw the AutoML Studio logo ("constellation") and write every icon file from it.

    python desktop/make_icons.py

The logo: points of a search space joined into a path that ends at the brightest star, the best model. It is
drawn here with Pillow at 8x and scaled down, never downscaled from one big picture: 16 and 24 px get their own
simpler drawing (fewer points, thicker lines), so the small icons stay sharp. Writes desktop/icon.png (1024 px,
also the tray icon), icon.ico (16-256 px), icon.icns, and docs/images/logo.svg (README and web favicon source).
"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
TOP, BOTTOM = (21, 144, 154), (11, 90, 99)          # background gradient
STAR, POINT = (124, 242, 201), (232, 246, 247)      # the best model (mint), other points (near white)

# coordinates on a 64-unit grid: (x, y, radius, opacity)
FULL = dict(lines=[[(15, 44), (25, 24), (36, 36), (48, 16)], [(25, 24), (19, 15)], [(36, 36), (47, 45)]], width=3,
            line_alpha=0.55,
            points=[(15, 44, 4, 1.0), (25, 24, 4.5, 1.0), (19, 15, 3, 0.8), (36, 36, 4, 1.0), (47, 45, 3, 0.8)],
            star=(48, 16, 6.5))
SMALL = dict(lines=[[(14, 46), (26, 24), (37, 38), (49, 15)]], width=5, line_alpha=0.7,  # 16 and 24 px
             points=[(14, 46, 5.5, 1.0), (26, 24, 5.5, 1.0), (37, 38, 5.5, 1.0)], star=(49, 15, 8))


def draw(size: int) -> Image.Image:
    spec = SMALL if size <= 24 else FULL
    ss = 8                                   # supersampling
    n = size * ss
    k = n / 64

    def u(v):
        return v * k

    grad = Image.new("RGBA", (1, n))
    for y in range(n):
        t = y / (n - 1)
        grad.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(TOP, BOTTOM)) + (255,))
    bg = grad.resize((n, n))
    mask = Image.new("L", (n, n), 0)
    inset = 1 if size <= 24 else 2           # small icons use the whole square
    ImageDraw.Draw(mask).rounded_rectangle((u(inset), u(inset), u(64 - inset), u(64 - inset)), radius=u(15), fill=255)
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    img.paste(bg, (0, 0), mask)

    lines = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(lines)
    for path in spec["lines"]:
        pts = [(u(x), u(y)) for x, y in path]
        d.line(pts, fill=POINT + (255,), width=round(u(spec["width"])), joint="curve")
        for x, y in pts:                     # round caps
            r = u(spec["width"]) / 2
            d.ellipse((x - r, y - r, x + r, y + r), fill=POINT + (255,))
    lines.putalpha(lines.getchannel("A").point(lambda a: round(a * spec["line_alpha"])))
    img = Image.alpha_composite(img, lines)

    d = ImageDraw.Draw(img)
    for x, y, r, alpha in spec["points"]:
        d.ellipse((u(x - r), u(y - r), u(x + r), u(y + r)), fill=POINT + (round(255 * alpha),))
    x, y, r = spec["star"]
    d.ellipse((u(x - r), u(y - r), u(x + r), u(y + r)), fill=STAR + (255,))
    return img.resize((size, size), Image.LANCZOS)


def svg() -> str:
    def c(x, y, r, fill, op=1.0):
        return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"{f" opacity={op!r}" if op < 1 else ""}/>'.replace("opacity=", 'opacity="').replace("/>", "/>") if False else \
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"' + (f' opacity="{op}"' if op < 1 else "") + "/>"
    hexc = lambda rgb: "#%02x%02x%02x" % rgb  # noqa: E731
    paths = "".join(f'<polyline points="{" ".join(f"{x},{y}" for x, y in p)}"/>' for p in FULL["lines"])
    pts = "".join(c(x, y, r, hexc(POINT), a) for x, y, r, a in FULL["points"])
    sx, sy, sr = FULL["star"]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            f'<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{hexc(TOP)}"/>'
            f'<stop offset="1" stop-color="{hexc(BOTTOM)}"/></linearGradient></defs>'
            f'<rect x="2" y="2" width="60" height="60" rx="15" fill="url(#g)"/>'
            f'<g fill="none" stroke="{hexc(POINT)}" stroke-width="{FULL["width"]}" stroke-linecap="round" '
            f'stroke-linejoin="round" opacity="{FULL["line_alpha"]}">{paths}</g>{pts}{c(sx, sy, sr, hexc(STAR))}</svg>')


def main():
    big = draw(1024)
    big.save(ROOT / "desktop" / "icon.png")
    sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [draw(s) for s in sizes]
    frames[-1].save(ROOT / "desktop" / "icon.ico", sizes=[(s, s) for s in sizes], append_images=frames[:-1])
    big.save(ROOT / "desktop" / "icon.icns")
    (ROOT / "docs" / "images").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "images" / "logo.svg").write_text(svg() + "\n", encoding="utf-8")
    print("wrote icon.png, icon.ico, icon.icns, docs/images/logo.svg")


if __name__ == "__main__":
    main()
