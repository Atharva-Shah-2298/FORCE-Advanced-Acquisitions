"""Assemble Fig. 2 from standalone panels (figures/panels/*.svg) into a 180 mm-wide SVG + PDF + PNG.
Fig. 1 is drawn on one canvas by fig1.py.

Panels are matplotlib SVGs in pt; positions below are in mm. Panel letters: 8 pt bold Arial, lowercase.
"""
import sys
from pathlib import Path

import svgutils.transform as sg

FIG = Path(__file__).resolve().parent
P = FIG / "panels"
OUT = FIG / "out"
PT = 72 / 25.4  # pt per mm


def build(name, height_mm, items, letters):
    fig = sg.SVGFigure(f"{180 * PT:.2f}pt", f"{height_mm * PT:.2f}pt")
    fig.root.set("viewBox", f"0 0 {180 * PT:.2f} {height_mm * PT:.2f}")
    els = []
    for panel, x, y in items:
        root = sg.fromfile(P / f"{panel}.svg").getroot()
        root.moveto(x * PT, y * PT)
        els.append(root)
    for s, x, y in letters:
        els.append(sg.TextElement(x * PT, y * PT, s, size=8, weight="bold", font="Arial"))
    fig.append(els)
    OUT.mkdir(exist_ok=True)
    fig.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def fig2():
    # "is it useful?": a speed (88 x 50) | b reuse (88 x 50)
    #                  c species + 7T, one row (180 x 44)
    #                  d transfer (56 x 50) | e ADNI glass (62 x 50) | f ADNI matched properties (56 x 50)
    return build("fig2", 50 + 3 + 44 + 3 + 50, [
        ("f2_speed", 3, 0),
        ("f2_reuse", 92, 0),
        ("f2_species", 0, 53),
        ("f2_transfer", 3, 100),
        ("f2_adni_glass", 61, 100),
        ("f2_adni_pairs", 124, 100),
    ], [("a", 0, 2.6), ("b", 89, 2.6), ("c", 0, 56.6), ("d", 0, 102.6), ("e", 58, 102.6), ("f", 121, 102.6)])


if __name__ == "__main__":
    for f in sys.argv[1:] or ["fig2"]:
        print(globals()[f]())
