#!/usr/bin/env python3
"""Draw Drill's app icon: a loop arrow (reps) around a dot (the spot you practice).

  python3 scripts/make-icon.py      # writes build-resources/icon.png (1024) and icon.ico (16-256)

Colors are the app's own (web/app.css: --panel, --line, --accent, --text). Drawn at 4x and
downsampled, so edges are smooth at every size.
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "build-resources"
BG, LINE, ACCENT, DOT = "#12151d", "#252a37", "#4cc9f0", "#e8ebf2"
S = 4096                      # drawing size (final 1024 x 4)
k = S / 1024                  # geometry below is in 1024-px units


def draw():
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    m, rad = 40 * k, 230 * k                                   # margin, corner radius
    d.rounded_rectangle([m, m, S - m, S - m], rad, fill=LINE)
    b = 10 * k                                                 # border width
    d.rounded_rectangle([m + b, m + b, S - m - b, S - m - b], rad - b, fill=BG)

    c, r, w = S / 2, 285 * k, 88 * k                           # loop center, radius, stroke
    a0, a1 = -42, 272                                          # arc from a0 clockwise to a1 (degrees, 0 = 3 o'clock)
    d.arc([c - r - w / 2, c - r - w / 2, c + r + w / 2, c + r + w / 2], a0, a1, fill=ACCENT, width=int(w))
    t = math.radians(a0)                                       # round cap at the tail
    d.ellipse([c + r * math.cos(t) - w / 2, c + r * math.sin(t) - w / 2,
               c + r * math.cos(t) + w / 2, c + r * math.sin(t) + w / 2], fill=ACCENT)
    t = math.radians(a1)                                       # arrowhead at the end, pointing clockwise
    p = (c + r * math.cos(t), c + r * math.sin(t))
    tan, nor = (-math.sin(t), math.cos(t)), (math.cos(t), math.sin(t))
    L, H = 125 * k, 105 * k                                    # head length, half-width
    base = (p[0] - tan[0] * 4 * k, p[1] - tan[1] * 4 * k)      # overlap the arc's end slightly
    d.polygon([(p[0] + tan[0] * L, p[1] + tan[1] * L),
               (base[0] + nor[0] * H, base[1] + nor[1] * H),
               (base[0] - nor[0] * H, base[1] - nor[1] * H)], fill=ACCENT)

    dr = 92 * k                                                # the spot
    d.ellipse([c - dr, c - dr, c + dr, c + dr], fill=DOT)
    return im


def main():
    OUT.mkdir(exist_ok=True)
    big = draw()
    big.resize((1024, 1024), Image.LANCZOS).save(OUT / "icon.png")
    sizes = [256, 128, 64, 48, 32, 24, 16]
    big.resize((256, 256), Image.LANCZOS).save(OUT / "icon.ico", sizes=[(s, s) for s in sizes])
    print(f"wrote {OUT / 'icon.png'} and {OUT / 'icon.ico'}")


if __name__ == "__main__":
    main()
